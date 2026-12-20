# test_camera_server.py
import socket

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind(('0.0.0.0', 9999))
server.listen(1)
print("ポート9999で待機中...")

while True:
    conn, addr = server.accept()
    print(f"接続がありました: {addr}")
    conn.close()