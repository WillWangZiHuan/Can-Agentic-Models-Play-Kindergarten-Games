"""Rounded, rate-independent elastic–plastic angular hinges for folded paper."""
import numpy as np

from .geometry import rotation


class PaperCreases:
    """The natural angle follows a physical fold only after its elastic range is exceeded."""

    def __init__(self, scene):
        joints = scene.joints
        self.names = sorted({n for j in joints for n in (j['body'], j['parent'])})
        self.parents = np.array([self.names.index(j['parent']) for j in joints])
        self.children = np.array([self.names.index(j['body']) for j in joints])
        self.axes = np.array([rotation(j['frame_q'])[:, 0] for j in joints])
        self.stiffness = np.array([j['spring_Nm_per_rad'] for j in joints])
        self.rest = np.array([j['rest_deg'] for j in joints], dtype=float)
        self.yield_angle = scene.parameters['crease_yield_angle_deg']
        self.resolution = scene.parameters['crease_target_resolution_deg']
        self.plastic_work_j = 0.

    def advance(self, orientations):
        q = np.asarray(orientations)
        parent, child = q[self.parents], q[self.children]
        # The hinge axis is authored in each body's local frame. Project the
        # vector part of the relative quaternion on it to obtain the axial twist.
        vector = (parent[:, :1] * child[:, 1:] - child[:, :1] * parent[:, 1:]
                  - np.cross(parent[:, 1:], child[:, 1:]))
        scalar = (parent * child).sum(axis=1)
        angle = np.degrees(2 * np.arctan2((vector * self.axes).sum(axis=1), scalar))
        angle = (angle + 180.) % 360. - 180.
        target = angle - np.clip(angle - self.rest, -self.yield_angle, self.yield_angle)
        delta = target - self.rest
        changed = np.flatnonzero(abs(delta) > self.resolution)
        self.plastic_work_j += float(np.sum(self.stiffness[changed] * np.deg2rad(self.yield_angle)
                                             * np.abs(np.deg2rad(delta[changed]))))
        self.rest[changed] = target[changed]
        return changed


class MountedPaperCreases:
    def __init__(self, scene, stage, root):
        from pxr import UsdPhysics
        self.material = PaperCreases(scene)
        self.targets = []
        self.discrete_hinges=set()
        self.intact_drive_attributes=[]
        self.joint_limits = []
        self.nominal_limits = []
        self.travel_margin = 2 * self.material.yield_angle
        self.relief = []
        self.edge_attachments=[]
        self.damaged = set()
        self.stage=stage;self.root=root;self.crushed_faces=set()
        self.creases_to_paper=[{n for n in (entry['parent'],entry['body']) if n!='bag'} for entry in scene.joints]

        self.nearby = []
        participants=[set((h['parent'],h['body']))-{'bag'} for h in scene.joints]
        for i,parts in enumerate(participants):
            affected={i}
            for _ in range(2):
                joined=set().union(*(participants[j] for j in affected))
                affected.update(j for j,p in enumerate(participants) if p & joined)
            self.nearby.append(affected)

        for joint in scene.joints:
            prim = stage.GetPrimAtPath(root + '/' + joint['name'])
            drive = UsdPhysics.DriveAPI.Get(prim, 'angular')
            if not np.isclose(drive.GetStiffnessAttr().Get(), joint['spring_Nm_per_rad'] * np.pi / 180.,
                              rtol=1e-6, atol=1e-10):
                raise ValueError('Mounted paper crease stiffness disagrees with its task')
            self.targets.append(drive.GetTargetPositionAttr())
            self.intact_drive_attributes.append((drive.GetStiffnessAttr(),drive.GetDampingAttr()))
            hinge = UsdPhysics.RevoluteJoint(prim)
            self.joint_limits.append((hinge.GetLowerLimitAttr(), hinge.GetUpperLimitAttr()))
            self.nominal_limits.append(tuple(joint['limits_deg']))
            spare=UsdPhysics.Joint(stage.GetPrimAtPath(root+'/'+joint['name']+'_yielded'))
            limits=UsdPhysics.LimitAPI.Get(spare.GetPrim(),'rotX')
            attachments=[]
            for j in range(2):
                for tag in ('spring','guard'):
                    edge=stage.GetPrimAtPath(root+'/'+joint['name']+f'_edge_{j}_{tag}')
                    if edge and edge.IsValid():attachments.append(UsdPhysics.Joint(edge).GetJointEnabledAttr())
            self.edge_attachments.append(attachments)
            self.relief.append((hinge.CreateJointEnabledAttr(True),spare.GetJointEnabledAttr(),
                                UsdPhysics.DriveAPI.Get(spare.GetPrim(),'rotX').GetTargetPositionAttr(),
                                (None,None)))
        from pxr import UsdGeom
        self.fold_faces=list(scene.parameters['paper_facets'])
        self.face_ids=[self.material.names.index(n) for n in self.fold_faces]
        self.local_tri=np.asarray(list(scene.parameters['paper_facets'].values()))
        rest=self.local_tri+np.array([scene.mapping()[n].position for n in self.fold_faces])[:,None,:]
        vertices=[set(map(tuple,np.round(tri,7))) for tri in rest]
        self.bonded_faces=[(i,j) for i in range(len(vertices)) for j in range(i+1,len(vertices)) if len(vertices[i]&vertices[j])>=2]
        self.face_pairs=np.asarray([(i,j) for i in range(len(vertices)) for j in range(i+1,len(vertices)) if not vertices[i]&vertices[j]])
        p=[];q=[]
        for n in self.material.names:
            matrix=UsdGeom.Xformable(stage.GetPrimAtPath(root+'/'+n)).GetLocalTransformation()
            rot=matrix.ExtractRotationQuat();p.append(list(matrix.ExtractTranslation()));q.append([rot.GetReal(),*rot.GetImaginary()])
        self.layer_poses=(np.array(p),np.array(q));self.creased_overlaps=set()
        self._soften(np.flatnonzero(abs(self.material.rest)>70))

        for index in range(len(self.targets)):
            self._update_travel(index)

    def _soften(self, trigger):
        from pxr import Sdf
        region=set().union(*(self.nearby[i] for i in trigger)) if len(trigger) else set()
        selected=region-self.damaged
        for i in sorted(selected):
            intact,soft,target,limits=self.relief[i]
            self.targets[i]=target
            self.joint_limits[i]=limits
            self._update_travel(i)
            with Sdf.ChangeBlock():
                target.Set(float(self.material.rest[i]))
                intact.Set(False)
                soft.Set(True)
                for anchor in self.edge_attachments[i]:anchor.Set(True)
        self.damaged.update(selected)
        if selected:
            affected_faces=set().union(*(self.creases_to_paper[i] for i in self.damaged))
            domain={i for i,faces in enumerate(self.creases_to_paper) if faces & affected_faces} | self.damaged
            # Preserve the five kinematic constraints and angular travel of
            # intact hinges. Only their bend and damper join the common solve.
            with Sdf.ChangeBlock():
                for index in sorted(domain-self.discrete_hinges-self.damaged):
                    k,c=self.intact_drive_attributes[index]
                    k.Set(0.)
                    c.Set(0.)
            self.discrete_hinges.update(domain)

        additions=set().union(*(self.creases_to_paper[i] for i in selected))-self.crushed_faces if selected else set()
        if additions:
            self._relieve_preloaded_faces(additions)
            from pxr import UsdPhysics
            all_faces=self.crushed_faces|additions
            for name in sorted(all_faces):
                body=self.stage.GetPrimAtPath(self.root+'/'+name)
                others=all_faces-{name} if name in additions else additions
                targets={self.root+'/'+n for n in others}
                if name in additions:
                    targets.add(self.root+'/bag')
                    sheet=self.stage.GetPrimAtPath(self.root+'/'+name+'/sheet_collider')
                    UsdPhysics.CollisionAPI(sheet).GetCollisionEnabledAttr().Set(True)
                for child in body.GetChildren():
                    if not child.GetName().startswith('shape_'):continue
                    rel=UsdPhysics.FilteredPairsAPI.Apply(child).CreateFilteredPairsRel()
                    existing={str(p) for p in rel.GetTargets()}
                    rel.SetTargets(sorted(existing|targets))
            self.crushed_faces=all_faces

    def _relieve_preloaded_faces(self, additions):
        # A new contact surface can be born on the wrong side of another sheet.
        # Treat those patches as permanently crushed instead of inserting a
        # stiff zero-penetration spring into an already overlapping configuration.
        from scipy.spatial.transform import Rotation
        xyz,quat=self.layer_poses
        rot=Rotation.from_quat(quat[self.face_ids][:,[1,2,3,0]]).as_matrix()
        tri=np.einsum('nij,nkj->nki',rot,self.local_tri)+xyz[self.face_ids,None,:]
        active=self.crushed_faces|additions
        pairs=self.face_pairs[[self.fold_faces[i] in active and self.fold_faces[j] in active and
                               (self.fold_faces[i] in additions or self.fold_faces[j] in additions)
                               for i,j in self.face_pairs]]
        if not len(pairs):return
        a,b=pairs.T
        overlapped=((tri[a].max(axis=1)>=tri[b].min(axis=1)) &
                    (tri[b].max(axis=1)>=tri[a].min(axis=1))).all(axis=1)
        pairs=pairs[overlapped]
        if not len(pairs):return
        a,b=pairs.T
        def edges(first,second):
            e1=second[:,1]-second[:,0];e2=second[:,2]-second[:,0]
            direction=np.roll(first,-1,axis=1)-first
            q=np.cross(direction,e2[:,None]);det=np.sum(e1[:,None]*q,axis=2)
            inv=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1e-13)
            origin=first-second[:,0,None];u=np.sum(origin*q,axis=2)*inv
            cross=np.cross(origin,e1[:,None]);v=np.sum(direction*cross,axis=2)*inv;t=np.sum(e2[:,None]*cross,axis=2)*inv
            return ((t>1e-6)&(t<1-1e-6)&(u>1e-6)&(v>1e-6)&(u+v<1-1e-6)).any(axis=1)
        crossing=edges(tri[a],tri[b])|edges(tri[b],tri[a])
        region=set(np.unique(pairs[crossing]).tolist())
        if not region:return
        # A connected patch of previously crushed material is mechanically linked
        # at its seams. Use its relaxed normal response when an activated layer
        # would otherwise be born already penetrating that patch.
        eligible={i for i,n in enumerate(self.fold_faces) if n in active}
        changed=True
        while changed:
            before=len(region)
            for a,b in self.bonded_faces:
                if a in eligible and b in eligible and (a in region or b in region):
                    region.update((a,b))
            changed=len(region)>before
        for i in sorted(region):
            name=self.fold_faces[i]
            if name in self.creased_overlaps:continue
            material=self.stage.GetPrimAtPath(self.root+'/'+name+'/InnerLayerMaterial')
            material.GetAttribute('physxMaterial:compliantContactStiffness').Set(200.)
            material.GetAttribute('physxMaterial:compliantContactDamping').Set(4.)
            self.stage.GetPrimAtPath(self.root+'/'+name+'/sheet_collider').GetAttribute('physxCollision:contactOffset').Set(.0005)
            self.creased_overlaps.add(name)

    def _update_travel(self, index):
        # A crease which has acquired a permanent set still needs elastic travel
        # around its new neutral angle. Fixed stops can otherwise oppose each
        # other around a closed loop of panels even after the applied load ends.
        rest = self.material.rest[index]
        nominal_lower, nominal_upper = self.nominal_limits[index]
        lower = max(-179., min(nominal_lower, rest - self.travel_margin))
        upper = min(179., max(nominal_upper, rest + self.travel_margin))
        low_attr, high_attr = self.joint_limits[index]
        if low_attr is None:return
        if abs(low_attr.Get() - lower) > self.material.resolution / 2:
            low_attr.Set(float(lower))
        if abs(high_attr.Get() - upper) > self.material.resolution / 2:
            high_attr.Set(float(upper))

    def advance(self, orientations, positions=None):
        if positions is None:
            from pxr import UsdGeom
            positions=[UsdGeom.Xformable(self.stage.GetPrimAtPath(self.root+'/'+n)).GetLocalTransformation().ExtractTranslation() for n in self.material.names]
        self.layer_poses=(np.asarray(positions),np.asarray(orientations))
        changed = self.material.advance(orientations)
        self._soften([i for i in changed if abs(self.material.rest[i]) > 70])
        for i in changed:
            self.targets[i].Set(float(self.material.rest[i]))
            self._update_travel(i)
        return changed
