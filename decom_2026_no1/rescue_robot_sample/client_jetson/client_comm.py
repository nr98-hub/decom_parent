import socket
import json
import threading
import time
from .utils.protocol import make_message, parse_message


class ClientComm:
    def __init__(self, host, port, safe_timeout=1.0):
        self.host = host
        self.port = port
        self.safe_timeout = safe_timeout
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(60)
        self.sock.connect((host, port))
        self.lock = threading.Lock()
        self.buffer = b""
        print(f"[ClientComm] Connected to {host}:{port}")

    # def send_message(self, msg_type, data):
    #     msg = make_message(msg_type, data)
    #     with self.lock:
    #         self.sock.sendall(msg)
    def send_message(self, data):
        msg = make_message(data)
        with self.lock:
            self.sock.sendall(msg)

    def receive_message(self):
        """複数JSONが一度に来た場合でも、最後の完全なJSONだけを返す"""
        try:
            chunk = self.sock.recv(4096)
            if not chunk:
                return None

            # 改行で複数JSONを分割
            parts = chunk.split(b"\n")

            # 最後に完全なJSONがあればそれを採用
            for raw_msg in reversed(parts):
                raw_msg = raw_msg.strip()
                if not raw_msg:
                    continue
                try:
                    return parse_message(raw_msg)
                except json.JSONDecodeError:
                    continue  # 途中の壊れたJSONはスキップ
            return None

        except (socket.timeout, ConnectionResetError):
            return None

    def start_command_listener(self):
        """サーバーからのコントローラー状態を受信し、共有stateを更新"""
        stop_event = threading.Event()
        lock = threading.Lock()
        state = {"buttons": [0]*12, "axes": [0.0]*6, "hats": [(0, 0)]}
        last_cmd_time = time.time()

        def listener():
            nonlocal last_cmd_time
            while not stop_event.is_set():
                msg = self.receive_message()
                if msg is not None:
                    with lock:
                        if "buttons" in msg:
                            state["buttons"][:] = msg["buttons"]
                        if "axes" in msg:
                            state["axes"][:] = msg["axes"]
                        if "hats" in msg:
                            state["hats"][:] = msg["hats"]
                    last_cmd_time = time.time()
                else:
                    # safe_timeoutを超えたら安全状態に戻す
                    if time.time() - last_cmd_time > self.safe_timeout:
                        with lock:
                            state["axes"] = [0.0]*6
                            state["buttons"] = [0]*12
                            state["hats"] = [(0, 0)]
                        last_cmd_time = time.time()

        t = threading.Thread(target=listener, daemon=True)
        t.start()
        return t, stop_event, state, lock

    def close(self):
        self.sock.close()


def take_controller(state, lock=None, debug=False):
    """stateをスレッドセーフに取得"""
    if lock:
        with lock:
            buttons = list(state.get("buttons", []))
            axes = list(state.get("axes", []))
            hats = list(state.get("hats", []))
    else:
        buttons = state.get("buttons", [])
        axes = state.get("axes", [])
        hats = state.get("hats", [])

    if debug:
        print("=== Controller State ===")
        for i, val in enumerate(buttons):
            print(f"ボタン{i}: {val}")
        for i, val in enumerate(axes):
            print(f"スティック{i}: {val}")
        if hats:
            print(f"ハットスイッチ0: {hats[0]}")
        print("========================")

    return buttons, axes, hats
