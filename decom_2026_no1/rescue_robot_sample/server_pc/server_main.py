from .server_comm import init_server, send_message, close_connection, receive_message
from .controller_input import init_controller, read_controller_state, normalize_axis
from .video_receiver import CameraServer
import pygame
import time
import threading

def main():
    global server_conn
    joystick = init_controller()
    server_conn = init_server(port=5000)  # サーバーを1回だけ初期化

    try:
        while True:
            state = read_controller_state(joystick)

            # スティック軸だけ正規化
            state['axes'] = normalize_axis(state.get('axes', []))

            send_message(server_conn, state)
            time.sleep(0.02)  # 50Hzくらいで送信
            # boxes = receive_message(server_conn)
    except KeyboardInterrupt:
        print("終了")
    finally:
        close_connection(server_conn)
        pygame.quit()

def receive_boxes_loop(server_conn, camera_server):

    while True:

        boxes = receive_message(server_conn)

        if boxes is None:
            continue

        camera_server.set_boxes(boxes)

if __name__ == "__main__":
    global server_conn
    camera_server = CameraServer()

    print("main started")
    
    # 1. コントローラー送信用のスレッドを起動 (ポート5000)
    main_thread = threading.Thread(
        target=main,
        daemon=True
    )
    main_thread.start()
    print("Controller thread started (Port 5000).")

    threading.Thread(
        target=receive_boxes_loop,
        args=(server_conn, camera_server),
        daemon=True
    ).start()

    # 2. カメラサーバーは「メインスレッド」で実行 (ポート9999)
    # ※OpenCVのGUI機能はメインスレッドでないと正常に動作しないため
    print("Starting Camera Server on main thread (Port 9999)...")
    camera_server.run()
