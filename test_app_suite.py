"""
VisionSentry AI - Comprehensive Automated Test Suite
"""
import os
import cv2
import unittest
import numpy as np
from ai_engine import (
    FaceEngine, PresenceSession,
    save_security_config, verify_security_pin,
    export_all_sessions_report, AlarmPlayer, is_valid_face_candidate
)


class TestVisionSentrySecurity(unittest.TestCase):
    def test_security_pin_auth(self):
        # Save PIN '4321'
        save_security_config("4321", pin_enabled=True)
        self.assertTrue(verify_security_pin("4321"))
        self.assertFalse(verify_security_pin("0000"))

        # Restore default PIN '1234'
        save_security_config("1234", pin_enabled=True)
        self.assertTrue(verify_security_pin("1234"))
        print("[PASS] Security PIN Authentication Test Passed!")


class TestVisionSentryAIEngine(unittest.TestCase):
    def setUp(self):
        self.engine = FaceEngine()

    def test_face_candidate_validation(self):
        # Blank / invalid noise candidate
        blank = np.zeros((20, 20, 3), dtype=np.uint8)
        self.assertFalse(is_valid_face_candidate(blank, is_video_mode=True))
        self.assertFalse(is_valid_face_candidate(None, is_video_mode=False))
        self.assertFalse(self.engine.verify_face_structure(blank, is_video_mode=False))
        print("[PASS] Face Candidate Validation Test Passed!")

    def test_non_face_rejection(self):
        # Texture/cloth non-face patch (flat solid blue/brown object with no eyes/facial structure)
        non_face_patch = np.full((100, 100, 3), (200, 100, 50), dtype=np.uint8)
        is_valid = self.engine.verify_face_structure(non_face_patch, is_video_mode=False)
        self.assertFalse(is_valid)
        print("[PASS] Non-Face Selection Rejection Test Passed!")

    def test_ai_adaptive_threshold_calculation(self):
        test_face = np.full((112, 112, 3), (120, 140, 180), dtype=np.uint8)
        cv2.circle(test_face, (40, 45), 6, (40, 30, 20), -1)
        cv2.circle(test_face, (72, 45), 6, (40, 30, 20), -1)
        cv2.ellipse(test_face, (56, 75), (15, 8), 0, 0, 180, (40, 30, 20), 2)

        bank = self.engine.create_target_profile_bank(test_face)
        info = self.engine.calculate_ai_adaptive_threshold(test_face, bank)

        self.assertIn('raw_threshold', info)
        self.assertIn('quality_score', info)
        self.assertGreaterEqual(info['raw_threshold'], 0.35)
        self.assertLessEqual(info['raw_threshold'], 0.50)
        print(f"[PASS] AI Adaptive Threshold Test Passed! Computed: {info['raw_threshold']} (Quality: {info['quality_score']}%)")

    def test_target_profile_bank_and_dual_mode_matching(self):
        # Realistic face crop with skin-tone values
        test_face = np.full((112, 112, 3), (120, 140, 180), dtype=np.uint8)
        cv2.circle(test_face, (40, 45), 6, (40, 30, 20), -1)
        cv2.circle(test_face, (72, 45), 6, (40, 30, 20), -1)
        cv2.ellipse(test_face, (56, 75), (15, 8), 0, 0, 180, (40, 30, 20), 2)

        bank = self.engine.create_target_profile_bank(test_face)
        self.assertGreater(len(bank), 0)

        # Test live mode match
        is_m_live, pct_live = self.engine.evaluate_target_match(test_face, bank, is_video_mode=False)
        self.assertTrue(is_m_live)
        self.assertGreaterEqual(pct_live, 80.0)

        # Test video mode match
        is_m_vid, pct_vid = self.engine.evaluate_target_match(test_face, bank, is_video_mode=True)
        self.assertTrue(is_m_vid)
        self.assertGreaterEqual(pct_vid, 80.0)
        print("[PASS] Target Profile Bank & Dual-Mode Matching Test Passed!")

    def test_session_tracking_and_report_export(self):
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        session1 = PresenceSession(1, 10.0, "00:00:10", 92.5, dummy_frame)
        session1.update(15.0, "00:00:15", 95.0, dummy_frame)

        sessions = [session1]
        test_export_dir = os.path.join(os.getcwd(), "test_exports")
        export_all_sessions_report(sessions, test_export_dir)

        csv_file = os.path.join(test_export_dir, "presence_sessions_summary.csv")
        html_file = os.path.join(test_export_dir, "presence_sessions_report.html")

        self.assertTrue(os.path.exists(csv_file))
        self.assertTrue(os.path.exists(html_file))
        print("[PASS] Presence Session Tracking & Report Export Test Passed!")

    def test_alarm_player(self):
        player = AlarmPlayer()
        player.start_alarm()
        player.stop_alarm()
        print("[PASS] Alarm Sound Player Test Passed!")


if __name__ == "__main__":
    unittest.main()
