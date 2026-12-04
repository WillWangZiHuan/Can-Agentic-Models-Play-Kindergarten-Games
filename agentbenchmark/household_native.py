"""Native contact-driven visible cleaning/damage. No scripted object movement."""
import gzip
import json
from .native import AgentBenchmarkEnv
from .household_evaluation import HouseholdState, audit, timed_report, update_contact_record


class HouseholdEnv(AgentBenchmarkEnv):
    def __init__(self,*args,**kwargs):
        self.household=None;self.visible_clean=set();self.visible_broken=False
        self.contact_substeps=[]
        self.paper_creases=None
        self.paper_bending=None
        self.crease_steps=0
        self.crease_log=None
        super().__init__(*args,**kwargs)
        import carb.settings
        settings=carb.settings.get_settings()
        settings.set_bool('/rtx/raytracing/fractionalCutoutOpacity',True)
        settings.set_bool('/rtx/pathtracing/fractionalCutoutOpacity',True)

    def reset(self,*args,**kwargs):
        super().reset(*args,**kwargs)
        self.household=HouseholdState(self.task_scene,self.dt/self.substeps)
        if self.substeps>1:
            actual=float(self.sim.sim.get_physics_dt())
            clock={'control_step_s':self.dt,'integration_step_s':actual,'substeps':self.substeps}
            (self.output/'physics_timebase.json').write_text(json.dumps(clock,indent=2)+'\n')
            if abs(actual*self.substeps-self.dt)>1e-9:raise RuntimeError('Paper integration clock disagrees with control')

    @property
    def substeps(self):
        return self.task_scene.parameters.get('physics_substeps_per_control_tick',1)

    def setup_sim_cfg(self,config):
        super().setup_sim_cfg(config)
        self.sim_cfg.sim.dt/=self.substeps
        self.sim_cfg.sim.render_interval*=self.substeps

    def sim_step(self,render=True):
        for index in range(self.substeps):
            if self.paper_bending is not None:
                self.paper_bending.step()
            super().sim_step(render=render and index==self.substeps-1)
            if self.substeps>1 and self.physics_observer is not None:
                sample={'pairs':self.contacts.current_pairs(),'event_end':len(self.contacts.events)}
                if index<self.substeps-1:
                    poses=self.household_frame.poses.copy()
                    for name,obj in self.objects.items():
                        xyz,quat=obj.get_world_pose()
                        pos=xyz.tolist()
                        pos[2]-=self.tabletop_z
                        poses[name]=[*pos,*quat.tolist()]
                    sample['poses']=poses
                self.contact_substeps.append(sample)

        if self.paper_creases is not None:
            model=self.paper_creases.material
            poses=[self.objects[name].get_world_pose() for name in model.names]
            changed=self.paper_creases.advance([q.tolist() for _,q in poses],[p.tolist() for p,_ in poses])
            self.crease_steps+=1
            if len(changed):
                self.crease_log.write(json.dumps({'control_step_since_reset':self.crease_steps,
                    'joint_indices':changed.tolist(),'rest_deg':model.rest[changed].tolist(),
                    'plastic_work_j':model.plastic_work_j})+'\n')

    def initialize_task_materials(self):
        if self.task_scene.task == 'sweep':
            # The foundation table is a cuboid. Use its exact bounding box for
            # contacts with millimetre-scale crumbs on the flat work surface.
            self.scene_manager._tables[0].set_collision_approximation("boundingCube")
        if self.task_scene.parameters.get('crease_material')=='elastic-plastic-fold-v1':
            from .paper_creases import MountedPaperCreases
            from .household_assets import _exclude_external_shapes_from_paper_inner
            from pxr import UsdPhysics
            sheet_root='/World/Tabletop'
            paper_names=list(self.task_scene.parameters['paper_facets'])
            sheets=[self.stage.GetPrimAtPath(sheet_root+'/'+n+'/sheet_collider') for n in paper_names]
            assert len(sheets)==32 and all(s.IsValid() for s in sheets)
            room={str(p.GetPath()) for p in self.stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI) and not str(p.GetPath()).startswith(sheet_root+'/')}
            fixtures={key:sorted(p for p in room if key in p) for key in ('/Table/','/Ground/','/robot0/','/robot1/')}
            assert all(fixtures.values()),fixtures
            def missing(sheet):
                recorded={str(p) for p in UsdPhysics.FilteredPairsAPI(sheet).GetFilteredPairsRel().GetTargets()}
                return len(room-recorded)
            before=[missing(p) for p in sheets]
            _exclude_external_shapes_from_paper_inner(self.stage,self.task_scene,sheet_root)
            after=[missing(p) for p in sheets]
            assert not any(after),after
            (self.output/'sheet-room-filters.json').write_text(json.dumps({'room_shapes':len(room),'sheets':len(sheets),'external_group_sizes':{k:len(v) for k,v in fixtures.items()},'missing_by_sheet_before':before,'missing_by_sheet_after':after},indent=2))
            self.paper_creases=MountedPaperCreases(self.task_scene,self.stage,'/World/Tabletop')
            from .paper_bending import YieldedPaperBending
            self.paper_bending=YieldedPaperBending(self.task_scene,self.paper_creases,self.stage,'/World/Tabletop',self.dt/self.substeps)
            self.crease_log=gzip.open(self.output/'paper_crease_updates.jsonl.gz','xt',compresslevel=1)

    def _post_setup_scene(self,sim):
        super()._post_setup_scene(sim)
        if self.task_scene.task == 'grocery' and 'paper_facets' in self.task_scene.parameters:
            self._bind_wrist_housing_material()
        if 'paper_solver_iterations' in self.task_scene.parameters:
            self._record_paper_solver()

    def _bind_wrist_housing_material(self):
        from pxr import Sdf, Usd, UsdPhysics, UsdShade

        coating = UsdShade.Material.Define(self.stage, '/World/WristHousingMaterial')
        material = UsdPhysics.MaterialAPI.Apply(coating.GetPrim())
        material.CreateStaticFrictionAttr(.15)
        material.CreateDynamicFrictionAttr(.1125)
        material.CreateRestitutionAttr(0.)
        coating.GetPrim().AddAppliedSchema('PhysxMaterialAPI')
        coating.GetPrim().CreateAttribute('physxMaterial:frictionCombineMode',
                                          Sdf.ValueTypeNames.Token).Set('min')
        links = {'link4', 'link5', 'link6', 'camera', 'camera_base'}
        applied = []
        for path, name in self.contacts.actor_names.items():
            if not name.startswith('robot:') or path.rsplit('/', 1)[-1] not in links:
                continue
            for prim in Usd.PrimRange(self.stage.GetPrimAtPath(path)):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    binding = UsdShade.MaterialBindingAPI.Apply(prim)
                    binding.Bind(coating, bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                                 materialPurpose='physics')
                    applied.append(str(prim.GetPath()))
        (self.output/'wrist_material.json').write_text(json.dumps(applied, indent=2)+'\n')

    def _record_paper_solver(self):
        from pxr import PhysxSchema,UsdPhysics
        params=self.task_scene.parameters
        scene_prim,=[p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        scene_api=PhysxSchema.PhysxSceneAPI(scene_prim)
        lo=[scene_api.GetMinPositionIterationCountAttr().Get(),scene_api.GetMinVelocityIterationCountAttr().Get()]
        hi=[scene_api.GetMaxPositionIterationCountAttr().Get(),scene_api.GetMaxVelocityIterationCountAttr().Get()]
        facets={}
        for name in params['paper_facets']:
            body=PhysxSchema.PhysxRigidBodyAPI(self.stage.GetPrimAtPath(self.objects[name].prim_path))
            facets[name]=[body.GetSolverPositionIterationCountAttr().Get(),body.GetSolverVelocityIterationCountAttr().Get()]
        expected=params['paper_solver_iterations']
        verified=all(a<=b<=c for a,b,c in zip(lo,expected,hi)) and all(v==expected for v in facets.values())
        evidence={'source':'mounted USD during native scene setup','scene_path':str(scene_prim.GetPath()),
                  'physics_device':str(self.device),'use_fabric':self.use_fabric,
                  'gpu_dynamics':scene_api.GetEnableGPUDynamicsAttr().Get(),
                  'control_step_s':self.dt,'integration_step_s':self.sim_cfg.sim.dt,
                  'integration_steps_per_control_tick':self.substeps,
                  'scene_solver_type':scene_api.GetSolverTypeAttr().Get(),'minimum':lo,'maximum':hi,
                  'requested_position_velocity':expected,'facets':facets,'verified':verified}
        (self.output/'paper_solver.json').write_text(json.dumps(evidence,indent=2)+'\n')
        if not verified:raise RuntimeError('Mounted paper solver settings disagree with the task scene')

    def capture_frame(self,tick):
        self.household_frame=super().capture_frame(tick)
        return self.household_frame

    def record_contacts(self,tick):
        from pxr import UsdGeom
        if self.substeps>1 and tick:
            if len(self.contact_substeps)!=self.substeps:raise RuntimeError('Missing household physics substep')
            for i,sample in enumerate(self.contact_substeps):
                sample['time_s']=(tick-1+(i+1)/self.substeps)*self.dt
            row=self.contacts.record(tick,substeps=self.contact_substeps)
            self.contact_substeps=[]
        else:
            row=self.contacts.record(tick)
        if abs(self.household_frame.t-tick*self.dt)>1e-9:raise RuntimeError('Household frame clock mismatch')
        update_contact_record(self.household,self.household_frame,row,self.episode.status=='running',self.substeps)
        report=self.household.report()
        for i in set(report['cleaned_cells'])-self.visible_clean:
            UsdGeom.Imageable(self.stage.GetPrimAtPath(f'/World/Tabletop/stains/cell_{i}')).MakeInvisible()
            self.visible_clean.add(i)
        if report['egg_broken'] and not self.visible_broken:
            UsdGeom.Imageable(self.stage.GetPrimAtPath('/World/Tabletop/eggs/damage')).MakeVisible()
            self.visible_broken=True

    def close(self):
        if self.paper_bending is not None:
            (self.output/'paper-bending.json').write_text(json.dumps(self.paper_bending.receipt(),indent=2))
        if self.crease_log is not None:
            self.crease_log.close()
        super().close()

    def audit_contacts(self,trace):
        if self.crease_log is not None:self.crease_log.close()
        self.contacts.close()
        with gzip.open(self.output/'contacts.jsonl.gz','rt',encoding='utf-8') as stream:
            result=audit(self.task_scene,trace,(json.loads(line) for line in stream))
        live=timed_report(self.household,self.substeps)
        if live!={k:v for k,v in result.items() if k!='pan_transferred_to_bin'}:
            raise RuntimeError('Visible household state and replay disagree')
        return result
