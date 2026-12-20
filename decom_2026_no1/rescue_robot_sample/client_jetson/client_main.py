# 180
# "C:\Users\admin\Downloads\archive (4)\my_yolov5_experiment\weights\best.pt"
from .client_comm import ClientComm, take_controller
from .motor_control import (
    pwm_setup,
    DCMotor,
    ServoMotor
)
from .camera_stream import CameraClient
from .yolo_inference import YOLOInference

import time
import threading


# ==================================================
# カメラ取得スレッド
# ==================================================

def camera_thread(
        stop_event,
        camera_client,
        shared_data,
        frame_lock):

    print("[Camera] thread start")

    while not stop_event.is_set():

        try:
            frame = camera_client.get_frame()

            if frame is not None:
                with frame_lock:
                    shared_data['frame'] = frame
            else:
                time.sleep(0.01)

        except Exception as e:
            if not stop_event.is_set():
                print(f"[Camera] Error: {e}")

            time.sleep(0.1)

    print("[Camera] thread stop")


# ==================================================
# YOLO検出スレッド
# ==================================================

def yolo_detection_thread(
        stop_event,
        yolo_run_event,
        shared_data,
        frame_lock,
        yolo_comm,
        model_path="best.pt",
        conf_threshold=0.3):

    print("[YOLO] thread start")

    try:
        model = YOLOInference(
            model_path=model_path
        )

        print("[YOLO] Model loaded")

    except Exception as e:
        print(f"[YOLO] Model load error: {e}")
        return

    last_frame = None

    while not stop_event.is_set():

        # YOLO実行許可がなければ待機
        if not yolo_run_event.is_set():
            time.sleep(0.01)
            continue

        try:
            with frame_lock:
                frame = shared_data.get('frame')

            if frame is None:
                time.sleep(0.01)
                continue

            if frame is last_frame:
                time.sleep(0.005)
                continue

            last_frame = frame

            # YOLO推論
            results = model.run_inference(frame)

            boxes = []

            for r in results:

                if r["conf"] > conf_threshold:

                    boxes.append({
                        "x1": int(r["x1"]),
                        "y1": int(r["y1"]),
                        "x2": int(r["x2"]),
                        "y2": int(r["y2"]),
                        "conf": float(r["conf"])
                    })

            yolo_comm.send_message({
                "boxes": boxes
            })

            print(f"[YOLO] Sent {len(boxes)} boxes")

        except Exception as e:
            print(f"[YOLO] Error: {e}")
            break

    print("[YOLO] thread stop")

# ==================================================
# メイン処理
# ==================================================

def run():

    print("[Main] Starting Jetson client")

    # ------------------------------
    # 停止イベント
    # ------------------------------

    camera_stop_event = threading.Event()
    yolo_stop_event = threading.Event()
    auto_stop_event = threading.Event()

    # YOLO推論実行許可
    yolo_run_event = threading.Event()

    # ------------------------------
    # 共有データ
    # ------------------------------

    shared_data = {
        'frame': None
    }

    frame_lock = threading.Lock()

    # ------------------------------
    # 通信オブジェクト
    # ------------------------------

    host = '192.168.0.100'

    comm = None
    yolo_comm = None
    camera_client = None

    listener_thread = None
    listener_stop_event = None
    listener_lock = None
    state = None

    camera_thread_obj = None
    yolo_thread_obj = None

    tire_motor = None
    tire_pca_pin = [0, 1]
    tire_do_pin = [11, 13]

    # ------------------------------
    # PWM設定
    # ------------------------------

    max_pwm = 4095
    dc_pwm = int(max_pwm * 0.8)
    half_pwm = int(max_pwm * 0.5)
    late_pwm = int(max_pwm * 0.3)

    updown_servo_angle = 102

    try:

        # ==================================================
        # 1. カメラ接続（9999）
        # ==================================================

        camera_client = CameraClient(
            server_ip=host
        )

        camera_client.connect()

        print("[Camera] Connected")

        # ==================================================
        # 2. コントローラー通信（5000）
        # ==================================================

        comm = ClientComm(
            host=host,
            port=5000
        )

        print("[Main] Controller communication connected")

        # ==================================================
        # 3. YOLO専用通信（5001）
        # ==================================================

        yolo_comm = ClientComm(
            host=host,
            port=5001
        )

        print("[Main] YOLO communication connected")

        # ==================================================
        # 4. カメラ取得スレッド開始
        # ==================================================

        camera_thread_obj = threading.Thread(
            target=camera_thread,
            args=(
                camera_stop_event,
                camera_client,
                shared_data,
                frame_lock
            ),
            daemon=True
        )

        camera_thread_obj.start()

        # ==================================================
        # 5. YOLOスレッド開始
        # ==================================================

        yolo_thread_obj = threading.Thread(
            target=yolo_detection_thread,
            args=(
                yolo_stop_event,
                yolo_run_event,
                shared_data,
                frame_lock,
                yolo_comm
            ),
            daemon=True
        )

        yolo_thread_obj.start()

        print("[Main] Camera and YOLO started")

        # ==================================================
        # 6. ハードウェア初期化
        # ==================================================

        pwm = pwm_setup()

        # 足回り
        tire_motor = DCMotor(pwm)

        for i in tire_pca_pin:
            tire_motor.pca_setup(i)

        for i in tire_do_pin:
            tire_motor.gpio_setup(i)

        # 上下移動用モーター
        updown_tire_motor = DCMotor(pwm)

        updown_tire_pca_pin = 2
        updown_tire_do_pin = 15

        updown_tire_motor.pca_setup(
            updown_tire_pca_pin
        )

        updown_tire_motor.gpio_setup(
            updown_tire_do_pin
        )

        # 回収機構
        kaisyu_motor = DCMotor(pwm)

        kaisyu_pca_pin = 3
        kaisyu_do_pin = 19

        kaisyu_motor.pca_setup(kaisyu_pca_pin)
        kaisyu_motor.gpio_setup(kaisyu_do_pin)

        # 上下サーボ
        updown_servo = ServoMotor(pwm)

        updown_servo.setup(
            4,
            updown_servo_angle
        )

        # ==================================================
        # 7. コントローラー受信スレッド開始
        # ==================================================

        (
            listener_thread,
            listener_stop_event,
            state,
            listener_lock
        ) = comm.start_command_listener()

        print("[Main] Controller listener started")

        # ==================================================
        # 8. メインループ
        # ==================================================

        press_count = 0
        previous_button_state = 0
        previous_button_state_2 = 0
        reverse = 1

        while True:

            buttons, axes, hats = take_controller(
                state,
                lock=listener_lock,
                debug=False
            )

            # ボタン8の押下検出
            current_buttons_state = (
                1 if buttons[8] == 1 else 0
            )

            current_buttons_state_2 = (
                1 if buttons[11] == 1 else 0
            )

            if (
                previous_button_state == 0
                and current_buttons_state == 1
            ):

                # YOLO ON/OFF切り替え
                if yolo_run_event.is_set():

                    yolo_run_event.clear()

                    print("[YOLO] 推論停止")

                else:

                    yolo_run_event.set()

                    print("[YOLO] 推論開始")

            if (
                previous_button_state_2 == 0
                and current_buttons_state_2 == 1
            ):
                if reverse == 1:
                    reverse = -1
                elif reverse == -1:
                    reverse = 1


            previous_button_state = current_buttons_state
            previous_button_state_2 = current_buttons_state_2

            # 緊急停止
            if buttons[9] == 1:

                print("[Main] 緊急停止！")

                tire_motor.all_stop(tire_pca_pin)

                time.sleep(0.1)
                continue

            # コントローラー状態表示
            print("buttons:", buttons)
            print("axes:", axes)
            print("hats:", hats)

            # 自動制御スレッド停止
            if (
                hasattr(run, 'auto_thread')
                and run.auto_thread.is_alive()
            ):

                auto_stop_event.set()

                run.auto_thread.join(timeout=1)

            # ==================================================
            # 足回り・回収機構
            # ==================================================

            if buttons[6] == 1:
                tire_motor.two_wheel_suspention(
                    tire_pca_pin,
                    tire_do_pin,
                    [late_pwm, late_pwm],
                    [-axes[1] * reverse, axes[4] * reverse]
                )

            elif buttons[4] == 1:
                tire_motor.two_wheel_suspention(
                    tire_pca_pin,
                    tire_do_pin,
                    [half_pwm, half_pwm],
                    [-axes[1] * reverse, axes[4] * reverse]
                )

            else:
            
                tire_motor.two_wheel_suspention(
                    tire_pca_pin,
                    tire_do_pin,
                    [dc_pwm, dc_pwm],
                    [-axes[1] * reverse, axes[4] * reverse]
                )

                # kaisyu_motor.motor_control(
                #     kaisyu_pca_pin,
                #     kaisyu_do_pin,
                #     0
                # )

            if buttons[7] == 1:

                tire_motor.two_wheel_suspention(
                    tire_pca_pin,
                    tire_do_pin,
                    [dc_pwm, dc_pwm],
                    [-axes[1] * reverse, axes[4] * reverse]
                )

                kaisyu_motor.motor_control(
                    kaisyu_pca_pin,
                    kaisyu_do_pin,
                    half_pwm,
                    forward=False
                )

            elif buttons[5] == 1:

                tire_motor.two_wheel_suspention(
                    tire_pca_pin,
                    tire_do_pin,
                    [dc_pwm, dc_pwm],
                    [-axes[1] * reverse, axes[4] * reverse]
                )

                kaisyu_motor.motor_control(
                    kaisyu_pca_pin,
                    kaisyu_do_pin,
                    half_pwm,
                    forward=True
                )

            else:

                tire_motor.two_wheel_suspention(
                    tire_pca_pin,
                    tire_do_pin,
                    [dc_pwm, dc_pwm],
                    [-axes[1] * reverse, axes[4] * reverse]
                )

                kaisyu_motor.motor_control(
                    kaisyu_pca_pin,
                    kaisyu_do_pin,
                    0
                )

            # ==================================================
            # 上下移動機構
            # ==================================================

            if buttons[1] == 1:

                updown_tire_motor.motor_control(
                    updown_tire_pca_pin,
                    updown_tire_do_pin,
                    max_pwm
                )

            elif buttons[2] == 1:

                updown_tire_motor.motor_control(
                    updown_tire_pca_pin,
                    updown_tire_do_pin,
                    half_pwm,
                    forward=False
                )

            else:

                updown_tire_motor.motor_control(
                    updown_tire_pca_pin,
                    updown_tire_do_pin,
                    0
                )

            # ==================================================
            # カメラサーボ
            # ==================================================

            if buttons[7] == 0:

                updown_servo_angle = (
                    updown_servo.servo_hat_control(
                        4,
                        200,
                        100,
                        updown_servo_angle,
                        -2,
                        [
                            hats[0][1],
                            hats[0][1]
                        ]
                    )
                )

            print(
                'camera_servo_angle:',
                updown_servo_angle
            )

            time.sleep(0.02)

    except KeyboardInterrupt:

        print("\n[Main] キーボード中断：終了します。")

    except Exception as e:

        print(f"[Main] Error: {e}")

    finally:

        print("[Main] Releasing resources...")

        # ==================================================
        # スレッド停止通知
        # ==================================================

        camera_stop_event.set()
        yolo_stop_event.set()
        auto_stop_event.set()

        if listener_stop_event is not None:
            listener_stop_event.set()

        # ==================================================
        # モーター停止
        # ==================================================

        if tire_motor is not None:

            try:
                tire_motor.all_stop(tire_pca_pin)
            except Exception as e:
                print("[Cleanup] Motor error:", e)

        # ==================================================
        # 通信切断
        # ==================================================

        # コントローラー通信
        if comm is not None:
            comm.close()

        # YOLO通信
        if yolo_comm is not None:
            yolo_comm.close()

        # ==================================================
        # カメラ切断
        # ==================================================

        if camera_client is not None:

            try:
                if hasattr(camera_client, 'close'):
                    camera_client.close()
            except Exception as e:
                print("[Cleanup] Camera error:", e)

        # ==================================================
        # スレッド終了待ち
        # ==================================================

        for thread in [
            camera_thread_obj,
            yolo_thread_obj,
            listener_thread
        ]:

            if thread is not None and thread.is_alive():

                thread.join(timeout=2.0)

                if thread.is_alive():
                    print(
                        "[Cleanup] Thread still running:",
                        thread.name
                    )

        # ==================================================
        # GPIOクリーンアップ
        # ==================================================

        try:
            import Jetson.GPIO as GPIO
            GPIO.cleanup()
        except Exception:
            pass

        print("[Main] Finished")


if __name__ == "__main__":
    run()
