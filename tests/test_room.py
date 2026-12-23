import unittest
from unittest.mock import patch
import numpy as np

from surveillance.activity import Activity, mouth_state
from surveillance.phone import Handling, grip
from surveillance.monitor import Monitor, room_devices, room_poses, unique_poses
from tests.test_activity import pose


class RoomTests(unittest.TestCase):
    def test_glass_reflection_never_becomes_a_repeated_person(self):
        from surveillance.heads import HeadDetector
        from unittest.mock import Mock
        net = Mock()
        # The right scan starts at x=560 and scales 720 pixels to 640.
        net.forward.return_value = np.array(
            [[[64,64,32,32,.93],[144,64,32,32,.93]]], np.float32).transpose(0,2,1)
        frame = np.full((720,1280,3),55,np.uint8)
        with patch("surveillance.heads.camera_networks",return_value=(net,)):
            detector = HeadDetector()
        for _ in range(2):
            self.assertEqual(detector.scan(frame,1),[(704,54,36,36)])
        frame[54:90,614:632] = 205
        self.assertIn((614,54,36,36),detector.scan(frame,1))

    @patch("surveillance.monitor.phone.infer")
    def test_left_seat_keeps_one_visible_wrist(self,infer):
        from surveillance.camera import desk_bounds
        m = Monitor.__new__(Monitor)
        m.aux = (None,None)
        l,t,r,b = desk_bounds(1280,720)
        self.assertLess(l,210)
        self.assertLess(t,390)
        m.desk = np.zeros((b-t,r-l,3),np.uint8)
        k = pose()
        k[9,:2] = (70,80)
        k[10,2] = 0
        infer.side_effect = [[], [([10,0,120,160],k)]]
        poses = []
        m._scan_desk(1280,720,poses)
        self.assertEqual(len(poses),1)
        np.testing.assert_allclose(poses[0][1][9,:2],[l+70,t+80])
        k[9,2] = 0
        infer.side_effect = [[], [([10,0,120,160],k)]]
        poses = []
        m._scan_desk(1280,720,poses)
        self.assertFalse(poses)

    def test_overhead_side_grips_require_raised_forearm_and_clear_device(self):
        from surveillance.phone import paired_hold
        p = pose()
        p[:5,2] = 0
        p[5:11,:2] = [(68,64),(46,100),(100,110),(60,184),(126,127),(113,149)]
        device = [125,89,30,52]
        self.assertTrue(paired_hold(p,device,[]))
        self.assertFalse(paired_hold(p,device,[(108,80,110,85)]))
        h = Handling(4,window=5,room=True)
        for t in (0,2,4):
            owners = h.update({1:p},[device],[],t,paired={tuple(device)})
            self.assertEqual(owners,{0:1} if t==4 else {})
        p[8,1] = 145
        self.assertFalse(paired_hold(p,device,[]))

    @patch("surveillance.monitor.phone.infer")
    def test_native_desk_capture_with_overlapping_people(self,infer):
        from surveillance.camera import desk_bounds
        from unittest.mock import Mock
        m = Monitor(live=True,track_max_age=4)
        m.models.clear()
        m.aux = (Mock(),Mock())
        m.pose_net = m.aux[1]
        frame = np.zeros((720,1280,3),np.uint8)
        l,t,r,b = desk_bounds(1280,720)
        m.desk = np.zeros(((b-t)*2,(r-l)*2,3),np.uint8)
        k = pose()
        k[:5,2] = k[7:9,2] = 0
        k[5:7,:2] = [(330,580),(368,640)]
        k[9:11,:2] = [(426,604),(469,640)]
        local = k.copy()
        local[:,:2] = (local[:,:2]-[l,t])*2
        other = k.copy()
        other[:,:2] -= [65,60]
        def predict(net,inputs,**kw):
            if inputs[1][-2:] == (1280,720) and kw.get("pose"):
                return [([190,430,330,285],other)]
            if inputs[1][-2:] == (2*(r-l),2*(b-t)):
                if kw.get("pose"):
                    return [([(290-l)*2,(480-t)*2,490,470],local)]
                return [([(432-l)*2,(599-t)*2,62,78],.88)]
            return []
        infer.side_effect = predict
        for i in range(3):
            m.analyze(frame,i*2)
            self.assertEqual(len(m.events),int(i==2))
        self.assertEqual(m.events[0].person,(290,480,245,235))
        self.assertEqual(m.events[0].phones,((432,599,31,39),))

    def test_follow_up_crop_never_votes_on_missing_frames(self):
        from surveillance.phone import pending_centers
        h = Handling(4,window=5,room=True)
        p = pose()
        p[9,:2] = (76,82)
        self.assertFalse(h.update({1:p},[[64,72,12,20]],[],0))
        self.assertFalse(h.update({1:p},[],[],2))
        np.testing.assert_allclose(pending_centers(h.history,4,4),[[70,82]])
        self.assertEqual(pending_centers(h.history,9,4),[])
        self.assertFalse(h.update({1:p},[[64,72,12,20]],[],4))

    def test_two_hands_at_laptop_edge_capture_and_cooldown(self):
        from surveillance.snapshots import SnapshotWriter
        from tempfile import TemporaryDirectory
        from datetime import datetime
        from unittest.mock import Mock
        monitor = Monitor(live=True,track_max_age=4)
        monitor.models.clear()
        monitor.aux = (Mock(),Mock())
        monitor.pose_net = monitor.aux[1]
        frame = np.zeros((720,1280,3),np.uint8)
        person = [290,480,245,235]
        points = pose()
        points[:5,2] = 0
        points[5:7,:2] = [(330,580),(368,640)]
        points[7:9,2] = 0
        points[9:11,:2] = [(426,604),(469,640)]
        monitor.head_hints = [(306,490,76,88)]
        def infer(net, inputs, **kw):
            if kw.get("workspaces") is not None:
                kw["workspaces"].append((464,500,120,170))
            # Only the tight two-wrist crop sees the device. The first
            # stage and normal hand mosaic miss it.
            if inputs[1][-2:] == (192,192):
                return [([80,73,31,39],.83)]
            return []
        with TemporaryDirectory() as root, patch("surveillance.monitor.phone.infer",side_effect=infer), patch(
                "surveillance.monitor.crop_pose",return_value=(person,points)):
            writer = SnapshotWriter(root,crop_phone=True)
            for i in range(4):
                monitor.analyze(frame,i*2)
                paths = writer.save(frame,monitor.events,i*2,datetime.now(),"Live")
                self.assertEqual(len(paths),int(i==2))
                if paths:
                    self.assertEqual(paths[0].parent.name,"phone_use")

    def test_laptop_edge_requires_verified_device_and_both_hands(self):
        p = pose()
        p[9:11,:2] = [(59,76),(81,91)]
        box = [63,71,14,20]
        laptop = [(79,45,100,70)]
        for mode in ("unverified","typing","screen","desk"):
            h = Handling(4,window=5,room=True)
            points = p.copy()
            if mode == "typing":
                points[10,:2] = (110,95)
            if mode == "desk":
                points[9:11,1] = 111
            for t in (0,2,4,6):
                self.assertFalse(h.update({1:points},[box],
                    [(55,45,100,70)] if mode=="screen" else laptop,t,
                    paired=() if mode=="unverified" else {tuple(box)}))

    def test_chest_side_grip_and_lowered_elbow_control(self):
        h = Handling(4,window=5,room=True)
        p = pose()
        p[9,:2] = (76,82)
        box = [64,72,12,20]
        for t in (0,2,4):
            owners = h.update({1:p},[box],[],t)
        self.assertEqual(owners,{0:1})
        p[7,1] = 82
        self.assertFalse(h.update({1:p},[box],[],6))
        self.assertEqual(h.rejections["unsupported"],1)

    def test_competing_screen_is_rejected_even_at_phone_size(self):
        from unittest.mock import Mock
        from surveillance.phone import infer, on_computer
        net = Mock()
        rows = np.zeros((1,84,1),np.float32)
        rows[0,:4,0] = [80,60,100,80]
        rows[0,66,0],rows[0,71,0] = .55,.60
        net.forward.return_value = rows
        computers = []
        found = infer(net,(None,(0,0,1,200,200)),workspaces=computers)
        self.assertTrue(on_computer(found[0][0],computers))

    @patch("surveillance.monitor.cv2.dnn.readNet")
    def test_preview_hides_screen_and_shows_supported_chest_phone(self,_):
        m = Monitor(live=True,track_max_age=4)
        m.models.clear()
        p = pose()
        p[9,:2] = (76,82)
        person = [10,0,120,160]
        m.poses = {tuple(person):p}
        chest,screen = [64,72,12,20],[180,30,80,50]
        with patch.object(m,'detect',return_value=([person],[screen,chest])):
            for t in (0,2,4):
                marks,_ = m.analyze(np.zeros((180,300,3),np.uint8),t)
                self.assertEqual([b for b,label in marks if label=="phone"],[chest])
                self.assertEqual(bool(m.events), t==4)
        self.assertEqual(m.events[0].phones,(tuple(chest),))

    def test_room_rejects_desk_motion_hidden_wrists_and_release(self):
        h = Handling(4, window=5, room=True)
        p = pose()
        box = [65,50,10,20]
        p[9:11,2] = 0
        for i in range(4):
            self.assertFalse(h.update({1:p},[box],[],i))
        p = pose()
        for i in range(4):
            p[9,0] = 70+10*i
            self.assertFalse(h.update({1:p},[[65+10*i,105,10,15]],[],4+i))
        p[9,:2] = (70,70)
        for i in range(3):
            owners = h.update({1:p},[box],[],8+i)
        self.assertEqual(owners,{0:1})
        p[9,:2] = (70,51)
        self.assertFalse(h.update({1:p},[box],[],11))

    def test_computer_contact_blocks_only_its_user_and_resets_votes(self):
        h = Handling(4, window=5, room=True)
        a,b = pose(),pose(220)
        a[9,:2],b[9,:2] = (70,70),(220,70)
        boxes = [[65,50,10,20],[215,50,10,20]]
        for i in range(6):
            computers = [(65,105,10,10)] if i == 2 else []
            owners = h.update({1:a,2:b},boxes,computers,i)
            self.assertEqual(owners, {} if i<2 else {1:2} if i<5 else {0:1,1:2})

    def test_monitor_class_is_a_workspace(self):
        from unittest.mock import Mock
        from surveillance.phone import infer
        net = Mock()
        rows = np.zeros((1,84,1),np.float32)
        rows[0,:4,0] = [80,60,100,80]
        rows[0,66,0] = .9
        net.forward.return_value = rows
        computers = []
        infer(net,(None,(0,0,1,200,200)),workspaces=computers)
        self.assertEqual(computers,[(30,20,100,80)])

    def test_room_phone_photo_excludes_neighbor(self):
        from datetime import datetime
        from surveillance.snapshots import Event, annotate
        frame = np.zeros((360,640,3),np.uint8)
        frame[:,300:] = 255
        event = Event("phone_use","possible phone use",1,(10,20,100,140),((95,60,30,45),))
        photo = annotate(frame,event,datetime.now(),"Live",crop_phone=True)
        self.assertLess(photo.shape[1],300)
        self.assertTrue(np.any(photo[-140:,113,0] == 255))
        self.assertFalse(np.any((photo[-140:] == 255).all(axis=2)))

    def test_reading_with_elbow_out_of_view(self):
        p = pose()
        p[7,2] = p[10,2] = 0
        p[9,:2] = (70,92)
        box = [64,72,12,21]
        h = Handling(2.5,window=5)
        for t in [0,.7,1.4]:
            owners = h.update({2:p},[box],[],t)
        self.assertEqual(owners,{0:2})
        self.assertEqual(h.update({2:p},[box],[(40,60,80,70)],2.1),{})

    def test_supported_landscape_and_keyboard(self):
        p = pose()
        p[7:9,2] = 0
        p[9:11,:2] = [(59,91),(81,91)]
        self.assertTrue(grip(p,[58,81,24,12]).held)
        p[9:11,:2] = [(59,118),(81,118)]
        self.assertFalse(grip(p,[58,109,24,12]).held)

    def test_profile_and_alternating_closest_hand(self):
        p = pose()
        p[5:7,0] = [62,78]
        p[9:11,:2] = [(60,87),(80,87)]
        h = Handling(2.5,window=5)
        for i in range(4):
            owners = h.update({2:p},[[61+i%2*2,68,16,20]],[],i*.5)
        self.assertEqual(owners,{0:2})

    @patch("surveillance.phone.infer")
    def test_tiled_detection_coordinates(self,infer):
        infer.side_effect = [ [([10,20,120,160],pose())], [] ]
        frame = np.zeros((1000,2000,3),np.uint8)
        found = room_poses(None,frame,[],0)
        self.assertEqual(found[0][0],[10,20,120,160])
        np.testing.assert_allclose(found[0][1][0,:2],[70,30])
        infer.side_effect = [ [], [] ]
        self.assertEqual(len(room_poses(None,frame,found,0)),1)

    @patch("surveillance.monitor.phone.infer", return_value=[])
    def test_analysis_width_still_searches_device_tiles(self, infer):
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.assertEqual(room_devices(None, frame, 0), [])
        self.assertEqual(infer.call_count, 2)
        infer.reset_mock()
        self.assertEqual(room_devices(None, np.zeros((360, 640, 3), np.uint8), 0), [])
        infer.assert_not_called()

    def test_duplicate_person_boxes_keep_the_larger_pose(self):
        points = pose()
        kept = unique_poses([([10,10,80,140], points), ([18,16,78,136], points)])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0][0], [10,10,80,140])

    def test_smoking_approaches_with_short_gaps(self):
        a = Activity(1.8)
        p = pose()
        p[9,:2] = (70,58)
        self.assertTrue(mouth_state(p))
        for t in (0,2):
            self.assertFalse(a.smoking_motion(1,pose(),t))
            self.assertEqual(a.smoking_motion(1,p,t+.7),t==2)
            self.assertEqual(a.smoke_evidence(1,t+.7,True),t==2)
        self.assertFalse(a.smoke_evidence(1,3,False))
        self.assertFalse(a.smoke_evidence(2,3,True))

    @patch('surveillance.monitor.cv2.dnn.readNet')
    def test_drinking_and_phones_block_smoking(self,_):
        m = Monitor()
        m.aux = (None,None)
        person = [10,0,120,160]
        frame = np.zeros((180,160,3),np.uint8)
        p = pose()
        m.poses = {tuple(person):p}
        with patch.object(m,'detect',return_value=([person],[])), patch('surveillance.monitor.score',return_value=.99):
            m.models = {'smoking':{}}
            for i in range(10):
                p[9,1] = 40 if i%2 else 110
                m.drinks = [(60,30,20,20)]
                m.analyze(frame,i*.5)
                self.assertFalse(m.events)

    @patch('surveillance.monitor.cv2.dnn.readNet')
    def test_smoking_alert_requires_repeated_visual_support(self,_):
        m = Monitor(track_max_age=2.5,confirmation_gap=1.8,live=True)
        m.aux = (None,None)
        m.models = {'smoking':{}}
        person = [10,0,120,160]
        frame = np.zeros((180,160,3),np.uint8)
        p = pose()
        m.poses = {tuple(person):p}
        with patch.object(m,'detect',return_value=([person],[])), patch('surveillance.monitor.score',return_value=.95):
            for i in range(4):
                p[9,1] = 40 if i%2 else 110
                m.analyze(frame,i*.9)
                self.assertEqual([e.category for e in m.events], ['smoking'] if i==3 else [])

    @patch('surveillance.monitor.cv2.dnn.readNet')
    def test_live_seated_snapshot_with_missing_elbow(self,_):
        from surveillance.snapshots import SnapshotWriter
        from datetime import datetime
        from tempfile import TemporaryDirectory
        m = Monitor(track_max_age=2.5,confirmation_gap=1.8,live=True)
        m.models.clear()
        person = [10,0,120,160]
        frame = np.zeros((180,160,3),np.uint8)
        p = pose()
        p[7,2] = p[10,2] = 0
        p[9,:2] = (70,92)
        m.poses = {tuple(person):p}
        with TemporaryDirectory() as folder, patch.object(m,'detect',return_value=([person],[[64,72,12,21]])):
            writer = SnapshotWriter(folder)
            for i in range(5):
                m.analyze(frame,i*1.2)
                paths = writer.save(frame,m.events,i*1.2,datetime.now().astimezone(),'Live')
                self.assertEqual(len(paths),int(i==2))
                if paths:
                    self.assertEqual(paths[0].parent.name,'phone_use')
                    self.assertTrue(paths[0].is_file())
