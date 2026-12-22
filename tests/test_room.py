import unittest
from unittest.mock import patch
import numpy as np

from surveillance.activity import Activity, mouth_state
from surveillance.phone import Handling, grip
from surveillance.monitor import Monitor, room_devices, room_poses, unique_poses
from tests.test_activity import pose


class RoomTests(unittest.TestCase):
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
