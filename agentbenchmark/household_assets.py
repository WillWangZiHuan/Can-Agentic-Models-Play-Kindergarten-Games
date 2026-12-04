"""Authored household products and the task's visible stain/damage state."""
import numpy as np
from .export import write_scene
from .appearance import pbr
from .household_meshes import Surfaces


def _paper_corner_filters(scene):
    # The strip at a sewn vertex must not collide with the strip on the
    # other side of the same vertex when the crease folds back on itself.
    bodies = scene.mapping()
    by_vertex = {}
    for name, vertices in scene.parameters['paper_facets'].items():
        body = bodies[name]
        rest = np.asarray(vertices) + body.position
        for point, index in zip(rest, (0, 0, len(body.parts)-1)):
            by_vertex.setdefault(tuple(point.round(8)), []).append((name, index))
    bonded = {frozenset((j['body'], j['parent'])) for j in scene.joints}
    pairs = {tuple(pair) for pair in scene.parameters.get('shared_corner_collision_pairs', ())}
    for strips in by_vertex.values():
        for i, (a, u) in enumerate(strips):
            for b, v in strips[i+1:]:
                if frozenset((a, b)) not in bonded:
                    pairs.add(tuple(sorted((f'{a}/shape_{u}', f'{b}/shape_{v}'))))
    return sorted(pairs)


def write_household_scene(scene,target):
    from pxr import Gf,Sdf,Usd,UsdShade
    write_scene(scene,target)
    stage=Usd.Stage.Open(str(target));surfaces=Surfaces(stage)
    def material(name,color,roughness=.6):
        return pbr(stage,'/World/HouseholdLooks/'+name,color,roughness=roughness)
    if scene.task=='wipe':
        stain=material('coffee_residue',(.30,.16,.06),.91)
        surfaces.texture(stain,'household_coffee.png',opacity=True)
        stain_shader=UsdShade.Shader(stage.GetPrimAtPath(str(stain.GetPath())+'/Surface'))
        stain_shader.CreateInput('round_edges_radius',Sdf.ValueTypeNames.Float).Set(0.)
        stain_shader.CreateInput('opacity_constant',Sdf.ValueTypeNames.Float).Set(.45)
        stain_shader.CreateInput('albedo_brightness',Sdf.ValueTypeNames.Float).Set(.4)
        stain_shader.CreateInput('diffuse_tint',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.70,.36,.12))
        h=scene.parameters['stain_cell_spacing_m']/2
        centers=np.asarray(scene.parameters['stain_centers_xy_m'])
        for i,(x,y) in enumerate(scene.parameters['stains_xy_m']):
            center=centers[np.argmin(np.linalg.norm(centers-[x,y],axis=1))]
            points=[(x+dx*h,y+dy*h,.0008) for dx,dy in [(-1,-1),(1,-1),(1,1),(-1,1)]]
            uv=[((u-center[0])/.052+.5,(v-center[1])/.052+.5) for u,v,z in points]
            surfaces.mesh(f'/World/stains/cell_{i}',points,[[0,1,2,3]],stain,uv)
    elif scene.task=='grocery':
        if 'paper_facets' in scene.parameters:
            from .kraft_bag import dress
            dress(stage,scene,surfaces)
            # Crushed folds put several linked strips in simultaneous contact.
            # Give the paper a damped normal response (N/m and N·s/m) so that
            # separating interlocked facets does not launch the lightweight sack.
            # The glued base remains rigid under the weight of the groceries.
            for name in scene.parameters['paper_facets']:
                mat = stage.GetPrimAtPath('/World/' + name + '/Material')
                mat.AddAppliedSchema('PhysxMaterialAPI')
                mat.CreateAttribute('physxMaterial:compliantContactStiffness',
                                    Sdf.ValueTypeNames.Float).Set(800.)
                mat.CreateAttribute('physxMaterial:compliantContactDamping',
                                    Sdf.ValueTypeNames.Float).Set(8.)
            # A crease trapped between the wrist and other facets can produce
            # a single solver impulse hundreds of times larger than normal.
            # The glued floor carries several times the full load on one point.
            for name in ('bag', *scene.parameters['paper_facets']):
                body = stage.GetPrimAtPath('/World/' + name)
                impulse = .025 if name == 'bag' else .012
                body.CreateAttribute('physxRigidBody:maxContactImpulse',
                                     Sdf.ValueTypeNames.Float).Set(impulse)
                body.CreateAttribute('physxRigidBody:maxDepenetrationVelocity',
                                     Sdf.ValueTypeNames.Float).Set(.5)
                # A light, broad panel loses energy to the air as it rotates.
                # Use native rigid-body bounds beyond the table-work envelope
                # to prevent a contact singularity from integrating a huge step.
                body.CreateAttribute('physxRigidBody:maxLinearVelocity',
                                     Sdf.ValueTypeNames.Float).Set(4.)
                body.CreateAttribute('physxRigidBody:maxAngularVelocity',
                                     Sdf.ValueTypeNames.Float).Set(1440.)
                if name != 'bag':
                    body.CreateAttribute('physxRigidBody:linearDamping',
                                         Sdf.ValueTypeNames.Float).Set(1.)
                    body.CreateAttribute('physxRigidBody:angularDamping',
                                         Sdf.ValueTypeNames.Float).Set(1.5)
                    paper_material = stage.GetPrimAtPath('/World/' + name + '/Material')
                    paper_material.GetAttribute('physics:staticFriction').Set(.45)
                    paper_material.GetAttribute('physics:dynamicFriction').Set(.35)
            if 'shared_corner_collision_pairs' in scene.parameters:
                from pxr import UsdPhysics
                for first,second in _paper_corner_filters(scene):
                    prim=stage.GetPrimAtPath('/World/'+first)
                    UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().AddTarget('/World/'+second)
            if 'paper_solver_iterations' in scene.parameters:
                # The crease network and the opposing fingertips load the same
                # thin panel. Resolve the competing constraints on the paper.
                position,velocity=scene.parameters['paper_solver_iterations']
                for name in scene.parameters['paper_facets']:
                    prim=stage.GetPrimAtPath('/World/'+name)
                    prim.GetAttribute('physxRigidBody:solverPositionIterationCount').Set(position)
                    prim.GetAttribute('physxRigidBody:solverVelocityIterationCount').Set(velocity)
            _add_yielding_seams(stage,scene)
            _facet_surfaces(stage,scene,triangular=True,shared_corner=True,slip=.15,stiffness=24000.0)
        else:
            from .model_assets import replace_visual
            replace_visual(stage,'bag','bag',scene.mapping()['bag'].color)
        broken = material('cracked_carton',(.23,.055,.025),.96)
        from .household_geometry import eggs_lid_height
        path=np.array([[-.048,-.021],[-.025,-.009],[-.014,-.016],[.009,.007],[.029,.001],[.047,.020]])
        points=[];faces=[]
        for start,end in zip(path,path[1:]):
            tangent=end-start;normal=np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
            offset=len(points)
            for fraction in np.linspace(0,1,17):
                center=start*(1-fraction)+end*fraction
                for side in [-1,1]:
                    x,y=center+side*.0012*normal
                    points.append((float(x),float(y),float(eggs_lid_height(x,y)+.00025)))
            faces.extend((offset+2*i,offset+2*i+1,offset+2*i+3,offset+2*i+2) for i in range(16))
        damage=surfaces.mesh('/World/eggs/damage',points,faces,broken)
        damage.CreateVisibilityAttr('invisible')
    elif scene.task=='sweep' and 'brush_rest' in scene.mapping():
        from .model_assets import remove_display_geometry
        rest=scene.mapping()['brush_rest']
        block=rest.parts[0]
        remove_display_geometry(stage,rest.name)
        surfaces.rounded_box('/World/brush_rest/rebuilt/block',block.center,block.size,.00035,
                             material('brush_rest',rest.color))
    from .asset_detail import refine
    refine(stage,scene)
    stage.GetRootLayer().customLayerData={**stage.GetRootLayer().customLayerData,
        'household_appearance':'authored-product-meshes-v3'}
    stage.GetRootLayer().Save()
def _add_yielding_seams(stage, scene):
    from pxr import Gf, UsdPhysics
    from .geometry import rotation

    parts = scene.mapping()
    facets = scene.parameters['paper_facets']
    for entry in scene.joints:
        path = '/World/' + entry['name']
        intact = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(path))
        yielded = UsdPhysics.Joint.Define(stage, path + '_yielded')
        yielded.CreateJointEnabledAttr(False)
        parent_target = intact.GetBody0Rel().GetTargets()
        child_target = intact.GetBody1Rel().GetTargets()
        parent_rotation = intact.GetLocalRot0Attr().Get()
        child_rotation = intact.GetLocalRot1Attr().Get()
        yielded.CreateBody0Rel().SetTargets(parent_target)
        yielded.CreateBody1Rel().SetTargets(child_target)
        yielded.CreateLocalPos0Attr(intact.GetLocalPos0Attr().Get())
        yielded.CreateLocalPos1Attr(intact.GetLocalPos1Attr().Get())
        yielded.CreateLocalRot0Attr(parent_rotation)
        yielded.CreateLocalRot1Attr(child_rotation)

        parent, child = entry['parent'], entry['body']
        paper = child if child in facets else parent
        anchor = np.array(entry['local_anchor'] if paper == child else entry['parent_anchor'])
        axis = rotation(entry['frame_q'])[:, 0]
        vertices = np.array(facets[paper])
        endpoints = np.argsort(np.linalg.norm(np.cross(vertices-anchor, axis), axis=1))[:2]
        for index, point in enumerate(vertices[endpoints] + parts[paper].position):
            joint = UsdPhysics.Joint.Define(stage, path + f'_edge_{index}_guard')
            joint.CreateJointEnabledAttr(False)
            joint.CreateBody0Rel().SetTargets(parent_target)
            joint.CreateBody1Rel().SetTargets(child_target)
            joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, point-parts[parent].position)))
            joint.CreateLocalPos1Attr(Gf.Vec3f(*map(float, point-parts[child].position)))
            joint.CreateLocalRot0Attr(parent_rotation)
            joint.CreateLocalRot1Attr(child_rotation)
            # The first endpoint locates the hinge. The second locates its axis
            # without imposing a second constraint on the length of the same edge.
            axes = ('transX', 'transY', 'transZ') if index == 0 else ('transY', 'transZ')
            for coordinate in axes:
                limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), coordinate)
                limit.CreateLowAttr(-0.00075)
                limit.CreateHighAttr(0.00075)

        prim = yielded.GetPrim()
        for coordinate in ('rotY', 'rotZ'):
            swing = UsdPhysics.DriveAPI.Apply(prim, coordinate)
            swing.CreateTypeAttr('force')
            swing.CreateStiffnessAttr(0.)
            swing.CreateDampingAttr(.0006*np.pi/180.)
            swing.CreateMaxForceAttr(.08)
            swing.CreateTargetPositionAttr(0.)
            swing.CreateTargetVelocityAttr(0.)

        # The neutral angle remains in USD. Paper bending supplies the moment.
        neutral = UsdPhysics.DriveAPI.Get(intact.GetPrim(), 'angular').GetTargetPositionAttr().Get()
        twist = UsdPhysics.DriveAPI.Apply(prim, 'rotX')
        twist.CreateTypeAttr('force')
        twist.CreateStiffnessAttr(0.)
        twist.CreateDampingAttr(0.)
        twist.CreateTargetPositionAttr(neutral)
        twist.CreateTargetVelocityAttr(0.)
        for coordinate in ('transX', 'transY', 'transZ'):
            translation = UsdPhysics.DriveAPI.Apply(prim, coordinate)
            translation.CreateTypeAttr('force')
            translation.CreateStiffnessAttr(0.)
            translation.CreateDampingAttr(2.*(750.*.00035)**.5)
            translation.CreateTargetPositionAttr(0.)
            translation.CreateTargetVelocityAttr(0.)


def _facet_surfaces(stage,scene, *, triangular, shared_corner, slip, stiffness):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    paper=scene.parameters['paper_facets']
    bodies=scene.mapping()
    neighbor={}
    for name,vertices in paper.items():
        for pt in np.asarray(vertices)+bodies[name].position:
            neighbor.setdefault(tuple(np.round(pt,7)),set()).add(name)
    # The faces that are glued to the bottom share its material vertices.
    base_points={tuple(np.round(np.asarray(vertices)[i]+bodies[name].position,7))
                 for name,vertices in paper.items() for i in range(3)
                 if (np.asarray(vertices)[i]+bodies[name].position)[2] < .007}
    for point in base_points:neighbor[point].add('bag')
    all_neighbors={}
    for adjacent in neighbor.values():
        for n in adjacent:all_neighbors.setdefault(n,set()).update(adjacent-{n})
    material=UsdShade.Material.Define(stage,'/World/InternalPaperContact')
    mat=material.GetPrim()
    standard=UsdPhysics.MaterialAPI.Apply(mat)
    standard.CreateStaticFrictionAttr(slip)
    standard.CreateDynamicFrictionAttr(.75*slip)
    standard.CreateRestitutionAttr(0.)
    mat.AddAppliedSchema('PhysxMaterialAPI')
    mat.CreateAttribute('physxMaterial:compliantContactStiffness',Sdf.ValueTypeNames.Float).Set(stiffness)
    mat.CreateAttribute('physxMaterial:compliantContactDamping',Sdf.ValueTypeNames.Float).Set(4.)
    for name,coordinates in paper.items():
        path='/World/'+name
        # The original strips keep their exterior contacts. The continuous
        # face below is the single collision surface between sheets of paper.
        f=np.asarray(coordinates)
        normal=np.cross(f[1]-f[0],f[2]-f[0])
        offset=normal/np.linalg.norm(normal)*bodies[name].parts[0].size[2]/2
        mesh=UsdGeom.Mesh.Define(stage,path+'/sheet_collider')
        mesh.CreatePointsAttr(np.concatenate((f-offset,f+offset)).tolist())
        mesh.CreateFaceVertexCountsAttr([3,3,4,4,4])
        mesh.CreateFaceVertexIndicesAttr([2,1,0,3,4,5,0,1,4,3,1,2,5,4,2,0,3,5])
        mesh.CreateSubdivisionSchemeAttr('none');mesh.MakeInvisible()
        prim=mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(False)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
        prim.AddAppliedSchema('PhysxCollisionAPI')
        prim.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(0.0065)
        prim.CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.)
        fork_path=Sdf.Path(path+'/InnerLayerMaterial')
        assert Sdf.CopySpec(stage.GetRootLayer(),material.GetPath(),stage.GetRootLayer(),fork_path)
        local_material=UsdShade.Material.Get(stage,fork_path)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(local_material,materialPurpose='physics')
        near=all_neighbors[name]
        unwanted=[Sdf.Path('/World/'+n) for n in sorted(near)] if shared_corner else []
        UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(unwanted)
    _exclude_external_shapes_from_paper_inner(stage,scene,'/World')


def _exclude_external_shapes_from_paper_inner(stage,scene,root):
    from pxr import Sdf,UsdPhysics
    paper=scene.parameters['paper_facets']
    sheet_paths={Sdf.Path(root+'/'+n+'/sheet_collider') for n in paper}
    # The glued floor participates in both internal and external contact.
    floor=Sdf.Path(root+'/bag/shape_0')
    external={p.GetPath() for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetPath() not in sheet_paths and p.GetPath()!=floor}
    for sheet in sorted(sheet_paths):
        rel=UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(sheet)).CreateFilteredPairsRel()
        own_body=sheet.GetParentPath()
        original=set(rel.GetTargets())
        rel.SetTargets(sorted(original|{p for p in external if not p.HasPrefix(own_body)}))
