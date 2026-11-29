import unittest
from unittest.mock import MagicMock, patch
from starlette.requests import Request

import trainer_server as server


def request(host="127.0.0.1", origin="http://127.0.0.1:8789", host_header="127.0.0.1:8789"):
    headers = [(b"host", host_header.encode())]
    if origin:
        headers.append((b"origin", origin.encode()))
    return Request({"type": "http", "scheme": "http", "method": "POST", "path": "/api/pocket/connect", "query_string": b"", "server": ("127.0.0.1", 8789), "client": (host, 12345), "headers": headers})


class PocketSetupApiTests(unittest.TestCase):
    def test_local_app_can_start_browser_setup(self):
        setup = MagicMock()
        setup.start.return_value = {"stage": "preparing", "busy": True}
        with patch.object(server, "_POCKET_SETUP", setup):
            result = server.pocket_setup_action("connect", request(), "en")
        self.assertEqual(result["stage"], "preparing")
        setup.start.assert_called_once_with("connect", "en")

    def test_lan_clients_and_other_websites_cannot_initiate_sign_in(self):
        setup = MagicMock()
        with patch.object(server, "_POCKET_SETUP", setup):
            for candidate in [request("192.168.1.5"), request(origin="https://other.example"), request(origin="null"), request(origin="http://other.example:8789", host_header="other.example:8789")]:
                self.assertEqual(server.pocket_setup_action("connect", candidate, "en").status_code, 403)
        setup.start.assert_not_called()

    def test_lan_clients_see_readiness_without_authorization_codes_or_accounts(self):
        setup = MagicMock()
        setup.status.return_value = {"ready": True, "busy": False, "agreement_url": "https://huggingface.co/kyutai/pocket-tts", "verification_url": "private-code-url", "user_code": "ABCD-EFGH", "account": "private-account"}
        with patch.object(server, "_POCKET_SETUP", setup):
            result = server.pocket_setup_status(request("192.168.1.5"), "en")
        self.assertTrue(result["ready"])
        self.assertFalse(result["local_access"])
        self.assertNotIn("user_code", result)
        self.assertNotIn("verification_url", result)
        self.assertNotIn("account", result)

    def test_setup_rejects_invalid_actions_and_busy_jobs(self):
        setup = MagicMock()
        with patch.object(server, "_POCKET_SETUP", setup):
            setup.start.side_effect = ValueError("Unknown action")
            self.assertEqual(server.pocket_setup_action("unknown", request(), "en").status_code, 400)
            setup.start.side_effect = RuntimeError("Already running")
            self.assertEqual(server.pocket_setup_action("connect", request(), "en").status_code, 409)

    def test_app_shutdown_cancels_setup_without_starting_any_jobs(self):
        setup = MagicMock()
        with patch.object(server, "_POCKET_SETUP", setup), patch.object(server, "_stop_auto_train_worker", return_value=True), patch.object(server, "_stop_training_runtime", return_value=True):
            server.stop_auto_train_worker_event()
        setup.cancel.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
