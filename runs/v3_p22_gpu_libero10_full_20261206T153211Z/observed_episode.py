"""Run the immutable entry point with an evaluator-only read of encoders after each MuJoCo substep."""
import json
from pathlib import Path
import runpy
import sys

import numpy as np

entry = Path(sys.argv.pop(1)).resolve()
sys.path.insert(0, str(entry.parent))
import recorder

attach = recorder.Recorder.attach
close = recorder.Recorder.close
on_step = recorder.Recorder.on_step

class Margins:
    def __init__(self, robot):
        self.indices = robot.model.qpos_adr[:7]
        self.limits = robot.model.limits[:7]
        self.rows = {'physics':[], 'control':[]}
        import mujoco
        free = np.flatnonzero(robot.m.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
        self.free_names = [robot.m.body(int(robot.m.jnt_bodyid[i])).name for i in free]
        self.free_q = robot.m.jnt_qposadr[free,None] + np.arange(7)
        self.free_v = robot.m.jnt_dofadr[free,None] + np.arange(6)
        self.object_poses, self.object_velocities = [], []
        joint_types=(int(mujoco.mjtJoint.mjJNT_HINGE),int(mujoco.mjtJoint.mjJNT_SLIDE))
        mechanism=np.flatnonzero(np.isin(robot.m.jnt_type,joint_types)
                                 & ~np.isin(robot.m.jnt_qposadr,robot.model.qpos_adr))
        self.mechanism_names=[robot.m.joint(int(i)).name for i in mechanism]
        self.mechanism_adr=robot.m.jnt_qposadr[mechanism]
        self.mechanism_positions=[]
        self.read('control', robot, robot.steps)

    def read(self, kind, robot, step):
        q = robot.d.qpos[self.indices]
        margins = np.minimum(q-self.limits[:,0], self.limits[:,1]-q)
        self.rows[kind].append((step, *margins))
        if kind == 'control':
            self.mechanism_positions.append(robot.d.qpos[self.mechanism_adr].copy())
            self.object_poses.append(robot.d.qpos[self.free_q].copy())
            self.object_velocities.append(robot.d.qvel[self.free_v].copy())

    def finish(self, folder):
        arrays = {k:np.asarray(v,dtype=float).reshape(-1,8) for k,v in self.rows.items()}
        np.savez_compressed(folder/'joint_margins.npz', **arrays)
        np.savez_compressed(folder/'free_body_motion.npz', body_names=np.asarray(self.free_names,dtype=str),
                            steps=arrays['control'][:,0].astype(int), qpos=np.array(self.object_poses),
                            qvel=np.array(self.object_velocities), mechanism_names=np.asarray(self.mechanism_names,dtype=str),
                            mechanism_qpos=np.array(self.mechanism_positions))
        summary={}
        for name,a in arrays.items():
            gaps=a[:,1:]
            count=len(a)
            location = np.unravel_index(np.argmin(gaps),gaps.shape) if count else None
            summary[name]=dict(samples=count, negative_samples=int(np.sum((gaps<0).any(axis=1))),
                nonpositive_samples=int(np.sum((gaps<=0).any(axis=1))), min_margin_rad=float(gaps.min()) if count else None,
                at_control_step=int(a[location[0],0]) if count else None, joint=int(location[1]+1) if count else None)
        (folder/'joint_margins.json').write_text(json.dumps(summary,indent=2)+'\n')

def attach_observer(self,harness):
    attach(self,harness)
    from atrace.v3_trace import V3Motion
    from functools import wraps
    # Observe only direct execute -> contact/transit attempts. Transit can itself call contact.
    execute_code = V3Motion.execute.__code__
    attempt_file = self.dir / 'candidate_attempts.jsonl'
    def observe_attempt(method, profile):
        @wraps(method)
        def observed(motion, item, *args, **kwargs):
            caller = sys._getframe(1)
            if caller.f_code is not execute_code:
                return method(motion, item, *args, **kwargs)
            indices = [caller.f_locals['i']] if profile == 'contact' else [row[0] for row in item]
            seg = caller.f_locals['segment']
            segment_index = caller.f_back.f_locals.get('i')
            row = dict(segment=seg['id'], index=segment_index, queue=len(harness.astra.calls), profile=profile,
                       offered=len(seg['candidates']), indices=indices, start=motion.rb.steps)
            try:
                result = method(motion, item, *args, **kwargs)
                row.update(ok=bool(result[0]), reason=result[1])
                return result
            finally:
                row['end'] = motion.rb.steps
                with attempt_file.open('a') as sink:
                    sink.write(json.dumps(row)+'\n')
        return observed
    for name,profile in (('_contact','contact'),('_transit','transit')):
        setattr(V3Motion,name,observe_attempt(getattr(V3Motion,name),profile))
    robot = harness.rb
    self.encoder_audit = Margins(robot)
    advance = robot.sim.step
    def sample(*args,**kw):
        outcome=advance(*args,**kw)
        self.encoder_audit.read('physics',robot,robot.steps+1)
        return outcome
    robot.sim.step=sample

def record_control(self,robot,ob):
    self.encoder_audit.read('control',robot,robot.steps)
    return on_step(self,robot,ob)

def close_observer(self):
    if not self.closed and hasattr(self,'encoder_audit'):
        self.encoder_audit.finish(self.dir)
    return close(self)

recorder.Recorder.attach = attach_observer
recorder.Recorder.on_step = record_control
recorder.Recorder.close = close_observer
sys.argv[0]=str(entry)
runpy.run_path(str(entry),run_name='__main__')
