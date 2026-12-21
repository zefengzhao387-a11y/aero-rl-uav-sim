"""Double-click entry point for the dashboard on the local machine."""

from http.client import HTTPConnection, HTTPException
from http.server import ThreadingHTTPServer
from pathlib import Path
import webbrowser


def is_dashboard_running(port):
    probe = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        probe.request("GET", "/")
        response = probe.getresponse()
        if response.status != 200:
            return False
        html = response.read(65536)
        return b"AERO-RL" in html and b'data-source="live"' in html
    except (OSError, HTTPException):
        return False
    finally:
        probe.close()


def launch(port=8765):
    if is_dashboard_running(port):
        webbrowser.open(f"http://127.0.0.1:{port}/")
        return

    print("正在启动海湾试验场…", flush=True)
    try:
        from interactive_sim_dashboard import DashboardHandler
    except (ImportError, OSError) as exc:
        print(f"本机仿真依赖未就绪，打开离线回放。{exc}")
        replay = Path(__file__).resolve().parent / "public_static_site" / "index.html"
        webbrowser.open(replay.as_uri())
        return

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    except OSError:
        # Leave unrelated applications on the default port alone.
        server = ThreadingHTTPServer(("127.0.0.1", 0), DashboardHandler)

    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"本机仿真已启动　{url}\n请保留此窗口，结束时按 Ctrl+C。", flush=True)
        try:
            webbrowser.open(url)
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    launch()
