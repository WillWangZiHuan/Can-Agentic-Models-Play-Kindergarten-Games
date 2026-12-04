"""Robot-backed dynamic apparatuses on the existing X5/PhysX installation."""
import json
from .native import AgentBenchmarkEnv
from .dynamic_motors import MotorDriver
from .dynamic_contacts import audit_run
from .dynamic_motion import train_contact_stop


class DynamicEnv(AgentBenchmarkEnv):
    def __init__(self,config,app,scene,*args,**kwargs):
        # CPU PhysX tensor kinematic targets need Fabric to reach RTX. The
        # foundation's CPU default is false; physics then moves the train
        # while its authored USD transform remains at the initial pose.
        config.sim.use_fabric=True
        self.motors=None
        self.motor_tick=0
        self.motor_active=False
        self.apparatus_start_tick=None
        super().__init__(config,app,scene,*args,**kwargs)
        for name in ('cam_left_wrist','cam_right_wrist'):
            self.camera_manager.camera_config[name].camera.ori=[0.,-115.,-90.]

    def setup_sim_cfg(self,config):
        super().setup_sim_cfg(config)
        if 'bounce_threshold_m_s' in self.task_scene.parameters:
            self.sim_cfg.sim.physx.bounce_threshold_velocity=self.task_scene.parameters['bounce_threshold_m_s']

    def _post_setup_scene(self,sim):
        super()._post_setup_scene(sim)
        # Fixed wider lenses for all six tasks, before calibration/first image.
        # The held bowl lies beyond the fingertips; the original lens crops it.
        for name,camera in zip(self.camera_manager.camera_names[0],self.camera_manager.cameras[0]):
            if name.endswith('_wrist'):
                camera.set_focal_length(camera.get_focal_length()*.6)

    def reset(self,*args,**kwargs):
        super().reset(*args,**kwargs)
        if self.task_scene.task=='catch':
            import carb
            from env.camera_manager.capture.render_sync import wait_for_latest_cameras
            carb.settings.get_settings().set_float('/rtx/translucency/worldEps',.0005)
            wait_for_latest_cameras(self,min_passes=20)
        self.motors=MotorDriver(self.task_scene,self.stage,root='/World/Tabletop',
                                tabletop_z=self.tabletop_z,device=self.device)
        self.motor_active=self.task_scene.task in ('train','push')
        if self.motor_active:self.apparatus_start_tick=0
        self._write_clock()

    def _write_clock(self):
        (self.output/'apparatus_clock.json').write_text(json.dumps({
            'mode':getattr(self,'api_clock_mode','development_simulation_time_requests_pause'),
            'start_physics_tick':self.apparatus_start_tick,'motor_tick':self.motor_tick,
            'dt':self.dt,'inference_latency_protocol':'client_rtt_v9' if hasattr(self,'api_clock_mode') else 'deferred_by_user'},indent=2)+'\n')

    def sim_step(self,render=True):
        driving = self.motors is not None and self.motor_active
        if driving:
            p = self.task_scene.parameters
            blocked = p.get('contact_stop', False) and train_contact_stop(self.contacts.active.values(), p['kinematic'])
            next_tick = self.motor_tick + int(not blocked)
            self.motors.apply(next_tick*self.dt)
        result=super().sim_step(render=render)
        if driving:
            self.motor_tick = next_tick
        return result

    def execute(self,request):
        if request['op']=='start':
            if self.task_scene.task not in ('catch','goalkeeper') or self.motor_active:
                return {'executed':False}
            # No truth-derived grasp oracle or automatic robot motion. Holding
            # the tool before starting is checked offline from contact evidence.
            self.motor_active=True
            self.apparatus_start_tick=self.episode.physics_steps
            self.record({'event':'apparatus_started','physics_tick':self.apparatus_start_tick})
            self._write_clock()
            return {'executed':True}
        return super().execute(request)

    def audit_contacts(self,trace):
        self._write_clock()
        self.contacts.close()
        return audit_run(self.task_scene,trace,self.output/'contacts.jsonl.gz',self.output/'apparatus_clock.json')
