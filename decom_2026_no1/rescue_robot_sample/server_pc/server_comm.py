import socket
import json

def init_server(host="0.0.0.0", port=9999):
    """
    サーバーを初期化してクライアントの接続を待つ。
    """
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((host, port))
    server_socket.listen(1)
    print(f"[SERVER] Listening on {host}:{port}...")
    conn, addr = server_socket.accept()
    print(f"[SERVER] Connected by {addr}")
    return conn

def send_message(conn, message: dict):
    """
    辞書をJSONに変換して送信する。
    """
    raw = json.dumps(message).encode("utf-8") + b"\n"
    conn.sendall(raw)


def receive_message(conn):
    """
    クライアントからのメッセージを受信してdictに変換する。
    改行(\n)を区切りとしてJSONを受け取る。
    """
    buffer = b""
    while True:
        chunk = conn.recv(4096)
        if not chunk:
            return None  # 接続が切れた
        buffer += chunk
        if b"\n" in buffer:
            raw_msg, buffer = buffer.split(b"\n", 1)
            return json.loads(raw_msg.decode("utf-8"))

def close_connection(conn):
    """
    接続を閉じる。
    """
    conn.close()

