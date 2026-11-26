"""Offline contract tests: simulated feedback only; never open a robot connection."""
from contextlib import nullcontext
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import motion_test as cli
import motion_trial as motion
from kortex_api.autogen.messages import Base_pb2, ControlConfig_pb2
from read_state import DiagnosticError


def configuration():
    return dict(sdk_version='2.8.0.post5', metadata=dict(
        actuator_count=7, read_errors={},
        product_configuration=dict(model='MODEL_ID_L53', degree_of_freedom=7,
            end_effector_type='END_EFFECTOR_TYPE_ROBOTIQ_2F_85',
            vision_module_type='VISION_MODULE_TYPE_L53_2D3D', wrist_type='WRIST_TYPE_SPHERICAL'),
        firmware_bundle=dict(main_bundle_version='2.8.0-r.8'),
        operating_mode=dict(operating_mode='RUN_MODE'),
        servoing_mode=dict(servoing_mode='SINGLE_LEVEL_SERVOING'),
        tool_configuration=dict(tool_transform=dict(x=0,y=0,z=.12,theta_x=0,theta_y=0,theta_z=0),
                                tool_mass=.831,tool_mass_center=dict(x=0,y=0,z=.0473)),
        payload_information=dict(payload_mass=0)),
        control_mode=dict(control_mode='IDLE'),stored_reference_frame=dict(reference_frame='CARTESIAN_REFERENCE_FRAME_TOOL'),
        hard_limits=dict(twist_linear=.5),soft_limits=dict(kinematic_limits_list=[
            dict(control_mode='CARTESIAN_JOYSTICK',twist_linear=.1),
            dict(control_mode='CARTESIAN_TRAJECTORY',twist_linear=.1)]))


class SimRobot:
    def __init__(self):
        self.now = 10.
        self.xyz = np.array([.2, .1, .4])
        self.velocity = np.zeros(3)
        self.commands = []
        self.stops = 0
        self.fail_send = False
        self.fail_stop = False
        self.fail_feedback_after_send = False
        self.config = configuration()

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.xyz += self.velocity * seconds
        self.now += seconds

    def configuration(self):
        return deepcopy(self.config)

    def feedback(self):
        if self.fail_feedback_after_send and self.commands and not self.stops:
            raise TimeoutError('simulated feedback timeout')
        banks = dict(fault_bank_a=0,fault_bank_b=0,warning_bank_a=0,warning_bank_b=0)
        base = dict(banks, active_state='ARMSTATE_SERVOING_MANUALLY_CONTROLLED'
                    if np.linalg.norm(self.velocity) else 'ARMSTATE_SERVOING_READY')
        for index,axis in enumerate('xyz'):
            base['tool_pose_'+axis] = float(self.xyz[index])
            base['tool_pose_theta_'+axis] = 0.
            base['tool_twist_linear_'+axis] = float(self.velocity[index])
            base['tool_twist_angular_'+axis] = 0.
        return dict(request_s=self.now-.001,receive_s=self.now,
                    feedback=dict(base=base,actuators=[dict(banks,position=180.,velocity=0.,torque=0.) for _ in range(7)]))

    def solve_ik(self, target, positions):
        return list(positions), dict(target)

    def send_twist(self, vector):
        self.commands.append(np.array(vector))
        self.velocity = np.array(vector)
        if self.fail_send:
            raise TimeoutError('command applied but response lost')

    def stop(self):
        self.stops += 1
        if self.fail_stop:
            raise TimeoutError('stop not delivered')
        self.velocity[:] = 0


class StopObservationTests(unittest.TestCase):
    def observe(self, robot, log=lambda row:None, sleep=None):
        return motion.stop_and_observe(robot,log,clock=robot.clock,sleep=sleep or robot.sleep)

    def test_rejected_state_keeps_raw_feedback_and_reason(self):
        robot=SimRobot()
        original=robot.feedback
        def feedback():
            sample=original()
            sample['feedback']['base']['active_state']='ARMSTATE_SERVOING_MANUALLY_CONTROLLED'
            return sample
        robot.feedback=feedback
        events=[]
        result=self.observe(robot,events.append)
        self.assertFalse(result['observed_stationary'])
        self.assertTrue(result['stop_rpc_returned'])
        self.assertEqual(robot.stops,1)
        self.assertGreater(len(events),8)
        self.assertEqual(len(events),result['observation_count'])
        self.assertTrue(all(not row['accepted'] for row in events))
        self.assertEqual(result['active_state_counts']['ARMSTATE_SERVOING_MANUALLY_CONTROLLED'],len(events))
        self.assertIn('ARMSTATE_SERVOING_MANUALLY_CONTROLLED',result['confirmation_failure']['reason'])
        self.assertIn('actuators',result['observations'][0]['feedback'])

    def test_warning_speed_and_slow_feedback_keep_measurements(self):
        for mutate in (
            lambda s:s['feedback']['actuators'][1].update(warning_bank_a=32),
            lambda s:s['feedback']['base'].update(tool_twist_linear_x=.0003),
            lambda s:s.update(request_s=s['receive_s']-.2),
        ):
            robot=SimRobot()
            original=robot.feedback
            def feedback():
                sample=original()
                mutate(sample)
                return sample
            robot.feedback=feedback
            result=self.observe(robot)
            self.assertFalse(result['observed_stationary'])
            self.assertTrue(result['rejection_counts'])
            self.assertIn('reason',result['confirmation_failure'])
            self.assertIn('feedback',result['observations'][0])
            self.assertEqual(result['observations'][0]['accepted'],False)

    def test_feedback_timeout_keeps_error_without_reusing_previous_sample(self):
        robot=SimRobot()
        original=robot.feedback
        count=0
        def feedback():
            nonlocal count
            count+=1
            if count%2==0:
                raise TimeoutError('simulated transport text must not be logged')
            return original()
        robot.feedback=feedback
        result=self.observe(robot)
        self.assertFalse(result['observed_stationary'])
        rejected=[row for row in result['observations'] if not row['accepted']]
        self.assertTrue(rejected)
        self.assertTrue(all('feedback' not in row for row in rejected))
        self.assertEqual(rejected[0]['error'],{'type':'TimeoutError'})

    def test_feedback_gaps_do_not_count_as_continuous_quiet(self):
        robot=SimRobot()
        result=self.observe(robot,sleep=lambda seconds:robot.sleep(.2))
        self.assertFalse(result['observed_stationary'])
        self.assertTrue(any(row.get('quiet_reset_reason')=='FEEDBACK_GAP_OVER_150MS'
                            for row in result['observations']))
        self.assertIn('continuous',result['confirmation_failure']['reason'])

    def test_logging_failure_preserves_in_memory_feedback_and_one_stop(self):
        robot=SimRobot()
        def log(row):
            raise OSError('simulated disk failure')
        result=self.observe(robot,log)
        self.assertEqual(robot.stops,1)
        self.assertFalse(result['observed_stationary'])
        self.assertGreater(result['observation_count'],8)
        self.assertIn('feedback',result['observations'][0])
        self.assertEqual(result['confirmation_failure'],{'type':'OSError'})

    def test_initial_stop_failure_never_continues_to_velocity(self):
        robot=SimRobot()
        original=robot.feedback
        def feedback():
            sample=original()
            if robot.stops:
                sample['feedback']['base']['active_state']='ARMSTATE_SERVOING_MANUALLY_CONTROLLED'
            return sample
        robot.feedback=feedback
        robot.stop_snapshot=Mock(return_value={'arm_state':{'data':{'active_state':'ARMSTATE_SERVOING_MANUALLY_CONTROLLED'}}})
        def idle(*args,**kwargs):
            return motion.observe_idle(*args,clock=robot.clock,sleep=robot.sleep,**kwargs)
        with patch.object(cli,'observe_idle',side_effect=idle), \
                patch.object(cli,'stop_and_observe',side_effect=lambda io,log:self.observe(io,log)):
            result=cli.execute_if_confirmed(robot,motion.TrialPlan('x'),robot.configuration(),
                    robot.feedback(),lambda row:None,lambda token:token,{})
        self.assertEqual(result['outcome'],'initial_stop_test_unconfirmed')
        self.assertEqual(result['command_attempts'],0)
        self.assertEqual(robot.commands,[])
        self.assertEqual(robot.stops,1)
        robot.stop_snapshot.assert_called_once()
        self.assertIn('supplementary_read_only_snapshot',result['stop'])

    def test_supplementary_snapshot_only_reads_and_retains_rpc_errors(self):
        robot=cli.TrialRobot.__new__(cli.TrialRobot)
        robot.read_options=object()
        robot.base=SimpleNamespace(
            GetArmState=Mock(return_value=Base_pb2.ArmStateInformation(active_state=7)),
            Stop=Mock(),SendTwistCommand=Mock())
        robot.control=SimpleNamespace(GetControlMode=Mock(return_value=ControlConfig_pb2.ControlModeInformation(control_mode=13)))
        result=robot.stop_snapshot()
        self.assertEqual(result['arm_state']['data']['active_state'],'ARMSTATE_SERVOING_READY')
        self.assertEqual(result['control_mode']['data']['control_mode'],'IDLE')
        robot.base.Stop.assert_not_called()
        robot.base.SendTwistCommand.assert_not_called()
        robot.control.GetControlMode.side_effect=TimeoutError('simulated private server text')
        result=robot.stop_snapshot()
        self.assertEqual(result['control_mode']['error'],{'type':'TimeoutError'})

    def test_manual_state_after_own_stop_passes_but_startup_remains_strict(self):
        robot=SimRobot()
        robot.connection_id=16
        original=robot.feedback
        def feedback():
            sample=original()
            sample['feedback']['base'].update(active_state='ARMSTATE_SERVOING_MANUALLY_CONTROLLED',
                                              active_state_connection_identifier=16)
            return sample
        robot.feedback=feedback
        with self.assertRaises(DiagnosticError):
            motion.check_feedback(robot.feedback(),robot.now,idle=True)
        result=self.observe(robot)
        self.assertTrue(result['observed_stationary'])
        self.assertEqual(result['local_command_connection_id'],16)
        self.assertEqual(robot.stops,1)

    def test_unknown_or_foreign_connection_blocks_even_stationary_feedback(self):
        for state in ('ARMSTATE_SERVOING_READY','ARMSTATE_SERVOING_MANUALLY_CONTROLLED'):
            for source in (None,0,15,17,'16'):
                sample=SimRobot().feedback()
                sample['feedback']['base']['active_state']=state
                if source is not None:
                    sample['feedback']['base']['active_state_connection_identifier']=source
                with self.subTest(state=state,source=source),self.assertRaises(DiagnosticError):
                    motion.check_feedback(sample,10.,idle=True,command_connection_id=16)
        for invalid in (0,-1,True,'16'):
            with self.assertRaises(DiagnosticError):
                motion.check_feedback(SimRobot().feedback(),10.,idle=True,command_connection_id=invalid)

    def test_matching_connection_never_bypasses_fault_velocity_or_freshness(self):
        for mutate in (
            lambda s:s['feedback']['actuators'][1].update(warning_bank_a=32),
            lambda s:s['feedback']['actuators'][1].update(fault_bank_a=1),
            lambda s:s['feedback']['actuators'][1].update(velocity=.1),
            lambda s:s['feedback']['base'].update(tool_twist_linear_x=.001),
            lambda s:s.update(request_s=9.8),
        ):
            sample=SimRobot().feedback()
            sample['feedback']['base'].update(active_state='ARMSTATE_SERVOING_MANUALLY_CONTROLLED',
                                              active_state_connection_identifier=16)
            mutate(sample)
            with self.assertRaises(DiagnosticError):
                motion.check_feedback(sample,10.,idle=True,command_connection_id=16)

    def test_source_switch_after_own_stop_latches_failure(self):
        robot=SimRobot()
        robot.connection_id=16
        original=robot.feedback
        count=0
        def feedback():
            nonlocal count
            count+=1
            sample=original()
            sample['feedback']['base'].update(active_state='ARMSTATE_SERVOING_MANUALLY_CONTROLLED',
                active_state_connection_identifier=17 if count==3 else 16)
            return sample
        robot.feedback=feedback
        result=self.observe(robot)
        self.assertFalse(result['observed_stationary'])
        self.assertTrue(result['state_change_source_conflict_observed'])
        self.assertIn('latched',result['confirmation_failure']['reason'])

    def test_pending_pre_stop_feedback_cannot_pass_until_own_source_arrives(self):
        robot=SimRobot()
        robot.connection_id=16
        original=robot.feedback
        count=0
        def feedback():
            nonlocal count
            count+=1
            sample=original()
            sample['feedback']['base'].update(active_state='ARMSTATE_SERVOING_MANUALLY_CONTROLLED',
                active_state_connection_identifier=15 if count<3 else 16)
            return sample
        robot.feedback=feedback
        result=self.observe(robot)
        self.assertTrue(result['observed_stationary'])
        self.assertFalse(result['state_change_source_conflict_observed'])
        self.assertTrue(all(not row['accepted'] for row in result['observations'][:2]))

    def test_own_api_state_survives_initial_stop_move_and_final_stop_checks(self):
        robot=SimRobot()
        robot.connection_id=16
        original=robot.feedback
        def feedback():
            sample=original()
            sample['feedback']['base']['active_state_connection_identifier']=16 if robot.stops else 15
            if robot.stops:
                sample['feedback']['base']['active_state']='ARMSTATE_SERVOING_MANUALLY_CONTROLLED'
            return sample
        robot.feedback=feedback
        def idle(*args,**kwargs):
            return motion.observe_idle(*args,clock=robot.clock,sleep=robot.sleep,**kwargs)
        def trial(*args,**kwargs):
            return motion.run_trial(*args,clock=robot.clock,sleep=robot.sleep,**kwargs)
        keyboard=SimpleNamespace(kbhit=lambda:False)
        with patch.object(cli,'observe_idle',side_effect=idle), \
                patch.object(cli,'stop_and_observe',side_effect=lambda io,log:self.observe(io,log)), \
                patch.object(cli,'run_trial',side_effect=trial), \
                patch.object(cli.time,'monotonic',side_effect=robot.clock), \
                patch.dict(sys.modules,{'msvcrt':keyboard}):
            result=cli.execute_if_confirmed(robot,motion.TrialPlan('x'),robot.configuration(),
                    robot.feedback(),lambda row:None,lambda token:token,{})
        self.assertTrue(result['passed'],result)
        self.assertEqual(robot.stops,2)
        self.assertGreater(result['command_attempts'],0)
        self.assertTrue(result['initial_stop_test']['observed_stationary'])
        self.assertTrue(result['stop']['observed_stationary'])

    def test_other_connection_during_motion_triggers_stop_without_next_velocity(self):
        robot=SimRobot()
        robot.connection_id=16
        original=robot.feedback
        def feedback():
            sample=original()
            sample['feedback']['base']['active_state_connection_identifier']=17 if robot.commands and not robot.stops else 16
            return sample
        robot.feedback=feedback
        result=motion.run_trial(robot,motion.TrialPlan('x'),robot.feedback(),lambda row:None,
                                clock=robot.clock,sleep=robot.sleep)
        self.assertEqual(result['command_attempts'],1)
        self.assertEqual(robot.stops,1)
        self.assertFalse(result['passed'])
        self.assertIn('connection=17',result['error']['reason'])

    def test_configuration_records_sdk_id_without_guessing_from_robot_state(self):
        adapter=cli.TrialRobot.__new__(cli.TrialRobot)
        adapter.router=SimpleNamespace(getConnectionId=Mock(return_value=16))
        adapter.base=object()
        adapter.control=SimpleNamespace(
            GetControlMode=Mock(return_value=ControlConfig_pb2.ControlModeInformation(control_mode=4)),
            GetCartesianReferenceFrame=Mock(return_value=ControlConfig_pb2.CartesianReferenceFrameInfo(reference_frame=3)),
            GetKinematicHardLimits=Mock(return_value=ControlConfig_pb2.KinematicLimits(twist_linear=.5)),
            GetAllKinematicSoftLimits=Mock(return_value=ControlConfig_pb2.KinematicLimitsList()))
        adapter.read_options=object()
        with patch.object(cli,'read_metadata',return_value=configuration()['metadata']), \
                patch.object(cli,'DeviceManagerClient'),patch.object(cli,'DeviceConfigClient'), \
                patch.object(cli,'VisionConfigClient'):
            result=adapter.configuration()
            self.assertEqual(result['local_connection_id'],16)
            self.assertEqual(adapter.connection_id,16)
            for bad in (0,None,'16'):
                adapter.router.getConnectionId.return_value=bad
                with self.assertRaises(DiagnosticError):
                    adapter.configuration()


class IKAdapterTests(unittest.TestCase):
    target=dict(x=.2,y=.1,z=.4,theta_x=0.,theta_y=0.,theta_z=0.)

    def make_adapter(self, values, identifiers=None, fk=None):
        response=Base_pb2.JointAngles()
        for index,value in enumerate(values):
            row=response.joint_angles.add()
            row.value=value
            if identifiers is not None:
                row.joint_identifier=identifiers[index]
        adapter=cli.TrialRobot.__new__(cli.TrialRobot)
        adapter.read_options=object()
        records=[]
        adapter.audit=records.append
        adapter.base=SimpleNamespace(
            ComputeInverseKinematics=Mock(return_value=response),
            ComputeForwardKinematics=Mock(return_value=Base_pb2.Pose(**(fk or self.target))))
        return adapter, records, response

    def test_default_identifiers_preserve_array_order_and_canonicalize_fk(self):
        values=[1.,340.,180.,214.,0.,310.,90.]
        adapter,records,raw=self.make_adapter(values)
        original=raw.SerializeToString()
        angles,_=adapter.solve_ik(self.target,values)
        self.assertEqual(angles,values)
        fk_request=adapter.base.ComputeForwardKinematics.call_args.args[0]
        self.assertEqual([j.joint_identifier for j in fk_request.joint_angles],list(range(7)))
        self.assertEqual([j.value for j in fk_request.joint_angles],values)
        self.assertEqual(raw.SerializeToString(),original)
        self.assertEqual(records[1]['kind'],'ik_response_raw')
        self.assertEqual([j['joint_identifier'] for j in records[1]['response']['joint_angles']],[0]*7)
        self.assertEqual(records[2]['interpretation'],'official_array_order_default_identifiers')

    def test_explicit_shuffled_ids_use_same_mapping_for_fk_and_joint_guard(self):
        identifiers=[6,2,1,5,0,4,3]
        adapter,records,_=self.make_adapter([100.+i for i in identifiers],identifiers)
        angles,_=adapter.solve_ik(self.target,[100.+i for i in range(7)])
        self.assertEqual(angles,[100.+i for i in range(7)])
        fk_request=adapter.base.ComputeForwardKinematics.call_args.args[0]
        self.assertEqual([j.value for j in fk_request.joint_angles],angles)
        self.assertEqual([j.joint_identifier for j in fk_request.joint_angles],list(range(7)))
        self.assertEqual(records[2]['interpretation'],'explicit_zero_based_identifiers')

    def test_wrong_count_ambiguous_ids_or_nonfinite_fail_before_fk(self):
        cases=[([],None),([0.]*6,None),([0.]*8,None),
               ([0.]*7,[0,1,1,3,4,5,6]),([0.]*7,[1]*7),([0.]*7,list(range(1,8))),
               ([0.]*6+[float('nan')],None),([float('inf')]+[0.]*6,None)]
        for values,identifiers in cases:
            with self.subTest(values=values,identifiers=identifiers):
                adapter,records,_=self.make_adapter(values,identifiers)
                with self.assertRaises(DiagnosticError):
                    adapter.solve_ik(self.target,[0.]*7)
                adapter.base.ComputeForwardKinematics.assert_not_called()
                self.assertEqual(records[-1]['kind'],'ik_response_raw')
                # Protobuf JSON encodes NaN/Infinity as strings, preserving the
                # diagnostic even though normal event logging forbids JSON NaN.
                json.dumps(records,allow_nan=False)

    def test_bad_seed_never_calls_ik(self):
        adapter,_,_=self.make_adapter([0.]*7)
        for positions in ([0.]*6,[0.]*6+[float('nan')]):
            with self.assertRaises(DiagnosticError):
                adapter.solve_ik(self.target,positions)
        adapter.base.ComputeInverseKinematics.assert_not_called()

    def test_default_ids_do_not_bypass_fk_or_joint_delta_checks(self):
        sim=SimRobot()
        for values,fk in (([180.]*7,dict(self.target,x=.202)),([183.]+[180.]*6,self.target)):
            adapter,_,_=self.make_adapter(values,fk=fk)
            with self.assertRaises(DiagnosticError):
                motion.validate_ik_path(adapter,sim.feedback(),motion.TrialPlan('x'))
            self.assertEqual(adapter.base.ComputeInverseKinematics.call_count,1)

    def test_ik_failure_retains_completed_samples_and_failed_target(self):
        sim=SimRobot()
        calls=0
        def solve(target,positions):
            nonlocal calls
            calls+=1
            if calls==2:
                raise DiagnosticError('simulated second target failure')
            return positions,target
        sim.solve_ik=solve
        results,records=[],[]
        with self.assertRaises(DiagnosticError):
            motion.validate_ik_path(sim,sim.feedback(),motion.TrialPlan('x'),result=results,log=records.append)
        self.assertEqual(len(results),1)
        self.assertEqual(results[0]['fraction'],0.)
        self.assertEqual(records[-1]['fraction'],.5)

    def test_failed_ik_report_contains_raw_response_and_never_asks_to_move(self):
        sim=SimRobot()
        adapter,_,_=self.make_adapter([180.]*6)
        adapter.configuration=sim.configuration
        adapter.feedback=sim.feedback
        def factory(router,audit):
            adapter.audit=audit
            return adapter
        def observe(*args,**kwargs):
            return motion.observe_idle(*args,clock=sim.clock,sleep=sim.sleep,**kwargs)
        args=SimpleNamespace(axis='x',direction='positive',distance_mm=2.,speed_mm_s=2.,
                             execute=True,stop_only=False,ip='192.168.1.10')
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(cli,'output_directory',return_value=Path(folder)), \
                patch.object(cli,'local_connection',return_value=nullcontext(object())), \
                patch.object(cli,'TrialRobot',side_effect=factory), \
                patch.object(cli,'observe_idle',side_effect=observe), \
                patch.object(cli.time,'monotonic',side_effect=sim.clock), \
                patch('builtins.input',side_effect=AssertionError('Unexpected motion authorization')), \
                patch('sys.stdout',new_callable=io.StringIO):
            self.assertEqual(cli.run(args),1)
            report=json.loads((Path(folder)/'report.json').read_text())
            self.assertEqual(report['phase'],'candidate_ik_check')
            self.assertEqual(report['ik_path_samples'],[])
            self.assertEqual(report['kinematics_diagnostics'][-1]['kind'],'ik_response_raw')
            self.assertIn('6 joint values',report['error']['reason'])
        adapter.base.ComputeForwardKinematics.assert_not_called()


class MotionTests(unittest.TestCase):
    def run_sim(self, robot=None, plan=None, log=lambda row:None, cancel=lambda:False):
        robot = robot or SimRobot()
        result = motion.run_trial(robot, plan or motion.TrialPlan('x'), robot.feedback(), log,
                                  clock=robot.clock, sleep=robot.sleep, cancel=cancel)
        return robot, result

    def test_plan_caps_and_nonfinite_values(self):
        for kwargs in (dict(distance_mm=float('nan')),dict(speed_mm_s=float('inf')),
                       dict(distance_mm=6),dict(distance_mm=0),dict(speed_mm_s=3),
                       dict(speed_mm_s=-1),dict(distance_mm=5,speed_mm_s=.5)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                motion.TrialPlan('x',**kwargs)
        self.assertEqual(motion.TrialPlan('z','negative').token,'MOVE -Z 2 MM')

    def test_configuration_rejects_changed_tool_mode_and_limits(self):
        motion.validate_configuration(configuration())
        for mutate in (
            lambda c:c.update(sdk_version='other'),
            lambda c:c['metadata']['tool_configuration'].update(tool_mass=1.1),
            lambda c:c['metadata']['payload_information'].update(payload_mass=.2),
            lambda c:c['metadata']['tool_configuration']['tool_transform'].update(z=.2),
            lambda c:c['control_mode'].update(control_mode='CARTESIAN_ADMITTANCE'),
            lambda c:c['hard_limits'].update(twist_linear=.001),
            lambda c:c['soft_limits'].update(kinematic_limits_list=[]),
        ):
            c = configuration()
            mutate(c)
            with self.assertRaises(DiagnosticError):
                motion.validate_configuration(c)

    def test_control_mode_is_separate_from_active_state_and_stationarity(self):
        for mode in motion.POSITION_CONTROL_MODES:
            with self.subTest(mode=mode):
                robot=SimRobot()
                robot.config['control_mode']['control_mode']=mode
                motion.validate_configuration(robot.configuration())
                motion.observe_idle(robot,lambda row:None,clock=robot.clock,sleep=robot.sleep)
                for active_state in ('ARMSTATE_SERVOING_PLAYING_SEQUENCE',
                                     'ARMSTATE_SERVOING_MANUALLY_CONTROLLED','ARMSTATE_IN_FAULT'):
                    sample=robot.feedback()
                    sample['feedback']['base']['active_state']=active_state
                    with self.assertRaises(DiagnosticError):
                        motion.check_feedback(sample,robot.now,idle=True)
                # READY alone cannot bypass actual motion or a warning either.
                for component,key,value in (('base','tool_twist_linear_x',.001),
                                            ('joint','velocity',.1),('joint','warning_bank_a',32)):
                    sample=robot.feedback()
                    target=sample['feedback']['base'] if component=='base' else sample['feedback']['actuators'][1]
                    target[key]=value
                    with self.assertRaises(DiagnosticError):
                        motion.check_feedback(sample,robot.now,idle=True)

    def test_force_and_unknown_control_modes_remain_blocked(self):
        for mode in ('JOINT_ADMITTANCE','NULL_SPACE_ADMITTANCE','FORCE_CONTROL',
                     'FORCE_CONTROL_MOTION_RESTRICTED','UNSPECIFIED_CONTROL_MODE',3,None):
            config=configuration()
            config['control_mode']['control_mode']=mode
            with self.subTest(mode=mode),self.assertRaises(DiagnosticError):
                motion.validate_configuration(config)

    def test_wrong_servoing_mode_error_includes_observed_value(self):
        config=configuration()
        config['metadata']['servoing_mode']['servoing_mode']='LOW_LEVEL_SERVOING'
        with self.assertRaisesRegex(DiagnosticError,'LOW_LEVEL_SERVOING'):
            motion.validate_configuration(config)

    def test_feedback_rejects_warning_missing_bank_stale_or_moving(self):
        robot = SimRobot()
        for mutate in (
            lambda s:s['feedback']['actuators'][1].update(warning_bank_a=32),
            lambda s:s['feedback']['actuators'][1].pop('fault_bank_a'),
            lambda s:s.update(request_s=robot.now-.2),
            lambda s:s.update(receive_s=robot.now-.2,request_s=robot.now-.201),
            lambda s:s['feedback']['base'].update(active_state='ARMSTATE_SERVOING_PLAYING_SEQUENCE'),
            lambda s:s['feedback']['actuators'][0].update(velocity=.2),
            lambda s:s['feedback']['actuators'][0].update(torque=float('nan')),
        ):
            sample=robot.feedback()
            mutate(sample)
            with self.assertRaises(DiagnosticError):
                motion.check_feedback(sample,robot.now,idle=True)

    def test_idle_observation_rejects_drift(self):
        robot = SimRobot()
        def drift(seconds):
            robot.sleep(seconds)
            robot.xyz[0] += .0003
        with self.assertRaises(DiagnosticError):
            motion.observe_idle(robot,lambda row:None,clock=robot.clock,sleep=drift)
        self.assertEqual(robot.stops,0)

    def test_positive_and_negative_trials_stop_with_measured_travel(self):
        for direction in ('positive','negative'):
            robot,result = self.run_sim(plan=motion.TrialPlan('y',direction))
            self.assertTrue(result['passed'],result)
            self.assertEqual(robot.stops,1)
            self.assertLessEqual(abs(result['final_metrics']['along_mm']-2),.1)
            self.assertTrue(all(np.linalg.norm(v) <= .002 for v in robot.commands))
            self.assertTrue(all(v[0] == v[2] == 0 for v in robot.commands))

    def test_send_timeout_still_stops_without_retry(self):
        robot=SimRobot()
        robot.fail_send=True
        _,result=self.run_sim(robot)
        self.assertEqual(len(robot.commands),1)
        self.assertEqual(robot.stops,1)
        self.assertTrue(result['stop']['observed_stationary'])
        self.assertFalse(result['passed'])

    def test_feedback_timeout_after_send_still_stops(self):
        robot=SimRobot()
        robot.fail_feedback_after_send=True
        _,result=self.run_sim(robot)
        self.assertEqual(robot.stops,1)
        self.assertTrue(result['stop']['observed_stationary'])
        self.assertFalse(result['passed'])

    def test_keyboard_interrupt_still_stops(self):
        robot=SimRobot()
        def cancel():
            if robot.commands:
                raise KeyboardInterrupt()
            return False
        _,result=self.run_sim(robot,cancel=cancel)
        self.assertEqual(robot.stops,1)
        self.assertFalse(result['passed'])

    def test_cancel_before_send_does_not_send_stop_or_velocity(self):
        robot,result=self.run_sim(cancel=lambda:True)
        self.assertEqual(robot.stops,0)
        self.assertEqual(robot.commands,[])
        self.assertFalse(result['passed'])

    def test_disk_failure_after_send_cannot_prevent_stop(self):
        def log(row):
            if row['kind'] in ('velocity_command_returned','after_stop_feedback'):
                raise OSError('disk full')
        robot,result=self.run_sim(log=log)
        self.assertEqual(robot.stops,1)
        self.assertFalse(result['passed'])
        self.assertFalse(result['stop']['observed_stationary'])

    def test_loop_stall_stops_before_next_velocity(self):
        robot=SimRobot()
        def sleep(seconds):
            robot.sleep(seconds + (.2 if robot.commands and not robot.stops else 0))
        result=motion.run_trial(robot,motion.TrialPlan('x'),robot.feedback(),lambda row:None,
                                clock=robot.clock,sleep=sleep)
        self.assertEqual(len(robot.commands),1)
        self.assertEqual(robot.stops,1)
        self.assertFalse(result['passed'])

    def test_wrong_axis_feedback_stops(self):
        robot=SimRobot()
        original=robot.send_twist
        def sideways(vector):
            original(vector)
            robot.xyz[1] += .001
        robot.send_twist=sideways
        _,result=self.run_sim(robot)
        self.assertEqual(robot.stops,1)
        self.assertFalse(result['passed'])

    def test_unconfirmed_stop_is_not_passed(self):
        robot=SimRobot()
        robot.fail_stop=True
        _,result=self.run_sim(robot)
        self.assertEqual(robot.stops,1)
        self.assertFalse(result['stop']['stop_rpc_returned'])
        self.assertFalse(result['stop']['observed_stationary'])
        self.assertFalse(result['passed'])

    def test_ik_joint_jump_and_fk_disagreement_rejected(self):
        robot=SimRobot()
        good=motion.validate_ik_path(robot,robot.feedback(),motion.TrialPlan('x'))
        self.assertEqual(len(good),3)
        for solve in (lambda t,p:([p[0]+3]+p[1:],t),
                      lambda t,p:(p,dict(t,z=t['z']+.002))):
            robot.solve_ik=solve
            with self.assertRaises(DiagnosticError):
                motion.validate_ik_path(robot,robot.feedback(),motion.TrialPlan('x'))

    def test_sdk_command_base_frame_zero_rotation_and_cap(self):
        robot=cli.TrialRobot.__new__(cli.TrialRobot)
        sent=[]
        robot.base=SimpleNamespace(SendTwistCommand=lambda msg,**kw:sent.append(msg))
        robot.motion_options=object()
        robot.send_twist([0,-.002,0])
        self.assertEqual(sent[0].reference_frame,Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE)
        for axis in 'xyz':
            self.assertEqual(getattr(sent[0].twist,'angular_'+axis),0)
        self.assertAlmostEqual(sent[0].twist.linear_y,-.002)
        for vector in ([.003,0,0],[float('nan'),0,0],[.002,.002,0]):
            with self.assertRaises(DiagnosticError):
                robot.send_twist(vector)
        self.assertEqual(len(sent),1)

    def test_confirmation_cancel_and_changed_configuration_send_nothing(self):
        robot=SimRobot()
        args=(robot,motion.TrialPlan('x'),robot.configuration(),robot.feedback(),lambda row:None)
        result=cli.execute_if_confirmed(*args,lambda token:'cancel',{})
        self.assertEqual(result['outcome'],'cancelled_without_commands')
        robot.config['stored_reference_frame']['reference_frame']='CARTESIAN_REFERENCE_FRAME_BASE'
        with self.assertRaises(DiagnosticError):
            cli.execute_if_confirmed(*args,lambda token:token,{})
        self.assertEqual(robot.stops,0)
        self.assertEqual(robot.commands,[])

    def test_confirmation_rejects_redundant_joint_motion_before_stop(self):
        robot=SimRobot()
        initial=robot.feedback()
        origin=motion.check_feedback(initial,robot.now,idle=True)[:2]
        origin[1][0] += .3
        with patch.object(cli,'observe_idle',return_value=(initial,origin)):
            with self.assertRaises(DiagnosticError):
                cli.execute_if_confirmed(robot,motion.TrialPlan('x'),robot.configuration(),initial,
                                         lambda row:None,lambda token:token,{})
        self.assertEqual(robot.stops,0)

    def test_stop_only_never_sends_velocity(self):
        robot=SimRobot()
        def observe(*args,**kwargs):
            return motion.observe_idle(*args,clock=robot.clock,sleep=robot.sleep,**kwargs)
        def stop(*args,**kwargs):
            return motion.stop_and_observe(*args,clock=robot.clock,sleep=robot.sleep,**kwargs)
        with patch.object(cli,'observe_idle',side_effect=observe),patch.object(cli,'stop_and_observe',side_effect=stop):
            result=cli.execute_if_confirmed(robot,None,robot.configuration(),robot.feedback(),
                                            lambda row:None,lambda token:token,{},stop_only=True)
        self.assertTrue(result['passed'])
        self.assertEqual(robot.stops,1)
        self.assertEqual(robot.commands,[])

    def test_default_read_only_run_never_sends_mutation(self):
        for axis,mode in ((None,'IDLE'),('x','ANGULAR_TRAJECTORY'),(None,'CARTESIAN_JOYSTICK')):
            robot=SimRobot()
            robot.config['control_mode']['control_mode']=mode
            def observe(*args,**kwargs):
                return motion.observe_idle(*args,clock=robot.clock,sleep=robot.sleep,**kwargs)
            args=SimpleNamespace(axis=axis,direction='positive',distance_mm=2.,speed_mm_s=2.,
                                 execute=False,stop_only=False,ip='192.168.1.10')
            with tempfile.TemporaryDirectory() as folder, \
                    patch.object(cli,'output_directory',return_value=Path(folder)), \
                    patch.object(cli,'local_connection',return_value=nullcontext(object())), \
                    patch.object(cli,'TrialRobot',return_value=robot), \
                    patch.object(cli.time,'monotonic',side_effect=robot.clock), \
                    patch.object(cli,'observe_idle',side_effect=observe), \
                    patch('builtins.input',side_effect=AssertionError('Unexpected confirmation')), \
                    patch('sys.stdout',new_callable=io.StringIO):
                self.assertEqual(cli.run(args),0)
                report=json.loads((Path(folder)/'report.json').read_text())
                self.assertTrue(report['read_only_checks_passed'])
                self.assertEqual(report['observed_modes']['control_mode'],mode)
                self.assertEqual(report['preflight_feedback']['feedback']['base']['active_state'],'ARMSTATE_SERVOING_READY')
            self.assertEqual(robot.stops,0)
            self.assertEqual(robot.commands,[])

    def test_active_trajectory_is_reported_and_never_sends_commands(self):
        robot=SimRobot()
        robot.config['control_mode']['control_mode']='ANGULAR_TRAJECTORY'
        sample=robot.feedback()
        sample['feedback']['base']['active_state']='ARMSTATE_SERVOING_PLAYING_SEQUENCE'
        robot.feedback=lambda:deepcopy(sample)
        args=SimpleNamespace(axis=None,direction='positive',distance_mm=2.,speed_mm_s=2.,
                             execute=False,stop_only=False,ip='192.168.1.10')
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(cli,'output_directory',return_value=Path(folder)), \
                patch.object(cli,'local_connection',return_value=nullcontext(object())), \
                patch.object(cli,'TrialRobot',return_value=robot), \
                patch.object(cli.time,'monotonic',side_effect=robot.clock), \
                patch('sys.stdout',new_callable=io.StringIO):
            self.assertEqual(cli.run(args),1)
            report=json.loads((Path(folder)/'report.json').read_text())
            self.assertEqual(report['phase'],'stationary_feedback_check')
            self.assertIn('ARMSTATE_SERVOING_PLAYING_SEQUENCE',report['error']['reason'])
        self.assertEqual(robot.stops,0)
        self.assertEqual(robot.commands,[])

    def test_offline_check_never_connects(self):
        with patch.object(cli,'local_connection',side_effect=AssertionError('Unexpected connection')), \
                patch('sys.argv',['motion_test.py','--check']),patch('sys.stdout',new_callable=io.StringIO):
            self.assertEqual(cli.main(),0)


if __name__ == '__main__':
    unittest.main()
