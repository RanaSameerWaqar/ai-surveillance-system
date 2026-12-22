import unittest
from unittest.mock import patch
import numpy as np
from surveillance.activity import Activity, body_visible, hand_at_mouth, room_visible
from surveillance.phone import hand_devices


def pose(x=70):
    points = np.zeros((17,3), np.float32)
    points[:11,2] = .95
    points[:5,:2] = (x,30)
    points[5:7,:2] = [(x-20,70),(x+20,70)]
    points[7:11,:2] = (x,110)
    return points


class ActivityTest(unittest.TestCase):
    def test_face_or_chair_without_torso(self):
        p = pose()
        self.assertTrue(body_visible([0,0,100,200],p))
        p[5:,2] = .05
        self.assertFalse(body_visible([0,0,100,200],p))
        self.assertFalse(body_visible([0,0,100,200],np.zeros_like(p)))

    def test_valid_standing_pose(self):
        p = pose()
        p[11:13,:2] = [(50,140),(90,140)]
        p[11:13,2] = .95
        self.assertTrue(body_visible([0,0,100,200],p))

    def test_valid_seated_pose(self):
        p = pose()
        p[11:13,:2] = [(55,120),(85,120)]
        p[11:13,2] = .95
        p[13:15,:2] = [(55,145),(85,145)]
        p[13:15,2] = .95
        self.assertTrue(body_visible([0,0,100,200],p))

    def test_face_and_shoulders_without_lower_landmarks(self):
        p = pose()
        p[11:15,2] = .05
        p[7:11,2] = .05
        self.assertFalse(body_visible([0,0,100,200],p))

    def test_valid_face_and_shoulders_with_plausible_arms(self):
        p = pose()
        p[11:17,2] = .05
        self.assertTrue(body_visible([0,0,100,200],p))

    def test_overhead_room_pose_accepts_tilted_desk_shoulders(self):
        p = pose()
        p[6,1] = 100
        p[11:13,:2] = [(48, 210), (92, 214)]
        self.assertFalse(body_visible([0,0,100,200], p))
        self.assertTrue(room_visible([0,0,100,200], p))
        p[6,:2] = (90, 160)
        p[5:7,2] = .05
        self.assertFalse(room_visible([0,0,100,200], p))

    def test_face_and_shoulders_with_impossible_arm_geometry(self):
        p = pose()
        p[11:17,2] = .05
        p[7:11,1] = 170
        self.assertFalse(body_visible([0,0,100,200],p))

    def test_face_and_shoulders_with_valid_raised_arms(self):
        p = pose()
        p[11:17,2] = .05
        p[7:11,:2] = [(60,55),(80,55),(55,45),(85,45)]
        p[7:11,2] = .95
        self.assertTrue(body_visible([0,0,100,200],p))

    def test_reversed_face_and_shoulders(self):
        p = pose()
        p[:5,1] = 90
        self.assertFalse(body_visible([0,0,100,200],p))

    def test_shoulders_outside_person_box(self):
        p = pose()
        p[5,0] = -1
        self.assertFalse(body_visible([0,0,100,200],p))

        p = pose()
        p[6,0] = 101
        self.assertFalse(body_visible([0,0,100,200],p))

    def test_implausible_shoulder_spacing(self):
        p = pose()
        p[5,0] = 70
        p[6,0] = 70
        self.assertFalse(body_visible([0,0,100,200],p))

        p = pose()
        p[5,1] = 70
        p[6,1] = 130
        self.assertFalse(body_visible([0,0,100,200],p))

    def test_posture_and_repeated_approach(self):
        activity = Activity(1.2)
        p = pose()
        p[9,:2] = (70,40)
        for t in range(8):
            self.assertFalse(activity.smoking_motion(1,p,t))
        for t in (8,10):
            self.assertFalse(activity.smoking_motion(1,pose(),t))
            self.assertEqual(activity.smoking_motion(1,p,t+1),t==10)

    def test_cropped_wrists_count_as_away_before_a_raise(self):
        activity = Activity(1.8)
        hidden = pose()
        hidden[9:11, 2] = 0
        raised = pose()
        raised[9, :2] = (70, 40)
        self.assertFalse(activity.smoking_motion(1, hidden, 0))
        self.assertFalse(activity.smoking_motion(1, raised, .7))
        self.assertFalse(activity.smoking_motion(1, hidden, 1.6))
        self.assertTrue(activity.smoking_motion(1, raised, 2.4))
        hold = Activity(1.8)
        self.assertFalse(hold.smoking_hold(2, raised, 0))
        self.assertTrue(hold.smoking_hold(2, raised, 1.3))

    def test_webcam_skin_hand_at_mouth(self):
        frame = np.zeros((200, 220, 3), np.uint8)
        points = pose()
        points[0,:2] = (110, 70)
        points[5:7,:2] = [(80, 120), (140, 120)]
        self.assertFalse(hand_at_mouth(frame, points))
        # Skin-colored hand beside the mouth.
        frame[70:125, 70:98] = (90, 140, 190)
        frame[70:125, 122:150] = (90, 140, 190)
        self.assertTrue(hand_at_mouth(frame, points))

    def test_handshake_and_motion_baseline(self):
        activity = Activity(1.2)
        for t in range(20):
            a,b = pose(),pose(130)
            a[9,:2] = b[10,:2] = (100,110+10*(t%2))
            self.assertFalse(activity.interaction({1:a,2:b},t))
        self.assertEqual(activity.threshold,.16)
        for t in (20,21):
            a,b = pose(),pose(130)
            a[9,:2] = (130,30)
            a[:11,1] += 12*(t==20)
            b[:11,1] += 12*(t==20)
            self.assertEqual(activity.interaction({1:a,2:b},t), t==21)

    def test_close_contact_needs_repeated_motion(self):
        activity = Activity(1.2)
        seated = Activity(1.2)
        for t in range(4):
            a, b = pose(), pose(108)
            self.assertFalse(seated.interaction({1: a, 2: b}, t))
            self.assertFalse(seated.harassment)
            a[9,:2] = (108, 30)
            a[:11,1] += 10 * t
            b[:11,1] += 10 * t
            activity.interaction({1: a, 2: b}, t)
            self.assertEqual(activity.harassment, t == 3)

    @patch("surveillance.phone.infer",return_value=[([130,80,60,80],.8)])
    def test_phone_zoom_remaps_coordinates(self, _):
        frame = np.zeros((200,220,3),np.uint8)
        boxes = hand_devices(None,frame,[([20,0,100,180],pose())])
        self.assertEqual(boxes,[[61,98,18,24]])


class PhoneUseTests(unittest.TestCase):
    def setUp(self):
        from surveillance.phone import Handling
        self.handling = Handling(.6)
        self.box = [65,50,10,20]
        self.points = pose()
        self.points[9,:2] = (70,70)

    def check(self, poses, boxes, computers=()):
        return [self.handling.update(poses,boxes,computers,t) for t in (0,.25,.5,.75)]

    def test_computer_and_device_on_desk(self):
        from surveillance.phone import on_computer
        self.assertTrue(on_computer(self.box, [(45,40,70,80)]))
        self.assertFalse(on_computer(self.box, [(60,48,18,16)]))
        self.assertFalse(any(self.check({1:self.points},[self.box],[(45,40,70,80)])))
        self.assertFalse(any(self.check({1:pose()},[self.box])))
        typing = pose()
        typing[10,2] = 0
        self.assertFalse(any(self.check({1:typing},[[66,94,8,16]])))

    def test_hand_near_head_without_device(self):
        self.points[9,:2] = (80,30)
        self.assertFalse(any(self.check({1:self.points},[])))

    def test_missing_or_ambiguous_wrist(self):
        self.assertFalse(any(self.check({1:self.points,2:self.points},[self.box])))
        self.points[9:11,2] = 0
        self.assertFalse(any(self.check({1:self.points},[self.box])))

    def test_webcam_face_phone_without_visible_wrists(self):
        from surveillance.phone import Handling, face_hold
        points = pose()
        points[9:11, 2] = 0
        box = [62, 18, 16, 28]
        self.assertIsNotNone(face_hold(points, box))
        from surveillance.phone import mouth_stick
        self.assertTrue(mouth_stick(points, [48, 36, 44, 8]))
        self.assertFalse(mouth_stick(points, box))
        from surveillance.phone import near_mouth
        self.assertTrue(near_mouth(points, [58, 28, 24, 20]))
        self.assertFalse(near_mouth(points, [20, 8, 12, 16]))
        ears = pose()
        ears[3, :2] = (90, 28)
        ears[4, :2] = (50, 28)
        ears[9:11, 2] = 0
        self.assertFalse(near_mouth(ears, [38, 18, 16, 28]))
        self.assertTrue(near_mouth(ears, [58, 28, 24, 20]))
        self.assertFalse(mouth_stick(ears, [36, 24, 28, 8]))
        handling = Handling(2.5, window=5, webcam=True)
        owners = {}
        for t in (0, .7, 1.4):
            owners = handling.update({3: points}, [box], [], t)
        self.assertEqual(owners, {0: 3})
        self.assertEqual(Handling(2.5, window=5).update({3: points}, [box], [], 2.1), {})

    def test_missed_frame_and_high_frame_rate(self):
        for i in range(12):
            boxes = [] if i==9 else [self.box]
            result = self.handling.update({1:self.points},boxes,[],i/20)
            self.assertEqual(bool(result),i>=8 and i!=9)

    def test_track_change_resets_confirmation(self):
        for i in range(4):
            self.assertFalse(self.handling.update({i:self.points},[self.box],[],i/4))

    def test_device_and_wrist_move_together(self):
        points = pose()
        points[10,2] = 0
        for i in range(3):
            points[9,0] = 70+10*i
            owners = self.handling.update({1:points},[[65+10*i,105,10,15]],[],i/4)
        self.assertEqual(owners,{0:1})

    def test_hand_near_face_needs_separate_visual_check(self):
        from surveillance.phone import near_face
        self.assertTrue(near_face([65,20,10,20], [([10,0,120,160],self.points)]))
        self.assertFalse(near_face([65,85,10,20], [([10,0,120,160],self.points)]))

    def test_yolo_discards_competing_laptop_label(self):
        from unittest.mock import Mock
        from surveillance.phone import infer
        model = Mock()
        output = np.zeros((1,84,2), np.float32)
        output[0,:4,:] = [[60,130],[60,130],[22,20],[50,40]]
        output[0,71,:] = .6
        output[0,67,0] = .9
        model.forward.return_value = output
        desktops = []
        result = infer(model,(None,(0,0,1,200,200)),workspaces=desktops)
        self.assertEqual(len(desktops),1)
        self.assertEqual([box for box,score in result],[[120,110,20,40]])

class OccludedPersonTests(unittest.TestCase):
    def test_people_behind_desks_and_duplicate_boxes(self):
        from surveillance.heads import extra_heads
        people = [[10,10,100,180]]
        heads = [(45,12,30,35),(90,40,16,20),(180,130,16,20)]
        self.assertEqual(extra_heads(people,heads),heads[1:])
        self.assertEqual(extra_heads([],heads),heads)

    def test_head_requires_repeat_and_matches_source_coordinates(self):
        from surveillance.heads import HeadDetector
        from unittest.mock import Mock
        net = Mock()
        net.forward.return_value = np.array([[[320,300,36,40,.58],
                                              [330,280,3,4,.99]]],np.float32).transpose(0,2,1)
        with patch("surveillance.heads.camera_networks",return_value=(net,)):
            detector = HeadDetector()
        frame = np.zeros((640,1120,3),np.uint8)
        self.assertEqual(detector.scan(frame,1),[])
        self.assertEqual(detector.scan(frame,0),[])
        self.assertEqual(detector.scan(frame,1),[(782,280,36,40)])
        net.forward.return_value = np.zeros((1,5,1),np.float32)
        self.assertEqual(detector.scan(frame,1),[])

    def test_live_phone_with_two_intermittent_misses(self):
        from surveillance.phone import Handling
        handling = Handling(2.5,window=5)
        p = pose()
        p[9,:2] = (70,70)
        for i in range(5):
            result = handling.update({1:p},[] if i%2 else [[65,50,10,20]],[],i*.7)
            self.assertEqual(bool(result),i==4)
