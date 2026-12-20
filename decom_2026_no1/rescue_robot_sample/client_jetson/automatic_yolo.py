from .motor_control import YOLOMotor
from .yolo_inference_onnx import YOLOInferenceONNX

import cv2
import time
import numpy as np


def semi_auto_run(
    stop_event,
    pwm,
    omni_drive,
    rescue_motor,
    rescue_servo,
    camera_client,
    shared_data,
    comm,
    model_path='best_6.onnx',
    conf_threshold=0.3,
    deadzone=50,
    center_x=320,
    search_speed=0.2,
    normal_angles=[478, 100],
    servo_pins=[6, 7],
    help_sleep_time=0.05,
    servo_wait_time=1,
    help_angle_offset=55
):
    print(f"[START] semi_auto_run function called.")
    print(f"[CONFIG] Model: {model_path}, Conf: {conf_threshold}, Deadzone: {deadzone}, CenterX: {center_x}")

    def _servo_setup(servo, angles, pins):
        print(f"[SERVO] Setting up servos. Pins: {pins}, Angles: {angles}")
        for pin, angle in zip(pins, angles):
            servo.setup(
                pin,
                int(angle)
            )
        print(f"[SERVO] Setup complete.")

    print("[INIT] Creating YOLOMotor instance...")
    yolo_motor = YOLOMotor(
        omni_drive=omni_drive,
        rescue_motor=rescue_motor,
        pwm=pwm,
        normal_angles=normal_angles,
        belt_pca=[4, 5],
        belt_gpio=[21, 23],
        servo_pins=servo_pins
    )
    print("[INIT] YOLOMotor created.")

    print(f"[INIT] Loading YOLO model from {model_path}...")
    model = YOLOInferenceONNX(
        model_path=model_path
    )
    print("[INIT] Model loaded.")

    help_mode = True
    print(f"[STATE] Initial help_mode: {help_mode}")

    try:
        print("[CHECK] Verifying camera client...")
        if not camera_client.cameras:
            raise RuntimeError(
                "CameraClient が初期化されていません"
            )
        print("[CHECK] Camera client OK.")

        print("[LOOP] Entering main control loop.")
        while not stop_event.is_set():
            print("[LOOP] --- Iteration Start ---")

            if not camera_client.loop_running:
                print(
                    "[WARN] CameraClient stopped."
                )
                break

            # frame = camera_client.cameras[0].get_latest_frame()
            # frame = shared_data['frame']
            frame = shared_data.get('frame')
            print(f"[LOOP] Frame acquired. Shape: {frame.shape if frame is not None else 'None'}")

            if frame is None:
                print("[LOOP] Frame is None. Sleeping...")
                time.sleep(0.01)
                continue

            ##################################
            # 推論
            ##################################
            print("[INFERENCE] Running inference...")
            results = model.run_inference(
                frame
            )
            boxes = []

            for r in results:
                boxes.append(
                    {
                        'x1': int(r['x1']),
                        'y1': int(r['y1']),
                        'x2': int(r['x2']),
                        'y2': int(r['y2']),
                        # 'class_name': r['class_name'],
                        'conf': float(r['conf'])
                    }
                )

            print('==================')
            print(boxes)
            print('==================')
            # raise Exception('stop')

            comm.send_message(
            {
                "boxes": boxes
            })
            print(f"[INFERENCE] Total detections: {len(results)}")

            valid = [
                r
                for r in results
                if r["conf"] > conf_threshold
            ]
            print(f"[INFERENCE] Valid detections (conf > {conf_threshold}): {len(valid)}")

            ##################################
            # 見失ったら探索
            ##################################
            if len(valid) == 0:
                print("[SEARCH] No valid detections. Entering search loop.")
            
            while (
                len(valid) == 0
                and
                not stop_event.is_set()
                and
                camera_client.loop_running
            ):
                print("[SEARCH] Executing search_damiyan('left')...")
                yolo_motor.search_damiyan(
                    "left",
                    speed=search_speed
                )

                # frame = camera_client.cameras[0].get_latest_frame()
                frame = shared_data['frame']
                print(f"[SEARCH] Re-acquired frame. Shape: {frame.shape if frame is not None else 'None'}")

                if frame is None:
                    print("[SEARCH] Frame is None during search. Sleeping...")
                    time.sleep(0.01)
                    continue

                print("[SEARCH] Running inference during search...")
                results = model.run_inference(
                    frame
                )
                boxes = []

                for result in results:
                    # for box in result.boxes:
                    #     x1, y1, x2, y2 = map(int, box.xyxy[0])

                    #     boxes.append({
                    #         "x1": x1,
                    #         "y1": y1,
                    #         "x2": x2,
                    #         "y2": y2
                    #     })
                    boxes = {
                        'x1': int(result['x1']),
                        'y1': int(result['y1']),
                        'x2': int(result['x2']),
                        'y2': int(result['y2']),
                        # 'class_name': result['class_name'],
                        'conf': float(result['conf'])
                    }
                comm.send_message(boxes)
                valid = [
                    r
                    for r in results
                    if r["conf"] > conf_threshold
                ]
                print(f"[SEARCH] Valid detections in search: {len(valid)}")

            if stop_event.is_set():
                print("[STOP] Stop event detected. Breaking loop.")
                break

            ##################################
            # 中心座標
            ##################################
            print("[TRACKING] Calculating center coordinates...")
            x_centers = [
                (r["x1"] + r["x2"]) / 2
                for r in valid
            ]
            obj_center_x = float(
                np.mean(
                    x_centers
                )
            )
            print(f"[TRACKING] Object Center X: {obj_center_x:.2f}")

            ##################################
            # 左右調整
            ##################################
            threshold_left = center_x - deadzone / 2
            threshold_right = center_x + deadzone / 2
            print(f"[ADJUST] Deadzone range: [{threshold_left}, {threshold_right}]")

            if obj_center_x < (
                center_x - deadzone / 2
            ):
                print(f"[ADJUST] Center ({obj_center_x:.2f}) < Left Threshold ({threshold_left}). Action: RIGHT")
                print("right")
                yolo_motor.search_damiyan(
                    "right",
                    speed=search_speed
                )
            elif obj_center_x > (
                center_x + deadzone / 2
            ):
                print(f"[ADJUST] Center ({obj_center_x:.2f}) > Right Threshold ({threshold_right}). Action: LEFT")
                print("left")
                yolo_motor.search_damiyan(
                    "left",
                    speed=search_speed
                )

            ##################################
            # 発見
            ##################################
            else:
                print(f"[FOUND] Center ({obj_center_x:.2f}) is within deadzone. Target LOCKED.")
                print("FOUND")
                yolo_motor.search_damiyan(
                    "found_stop"
                )

                if help_mode:
                    print(f"[RESCUE] help_mode is True. Preparing rescue servos.")
                    help_angles = [
                        normal_angles[0]
                        -
                        help_angle_offset,
                        normal_angles[1]
                        +
                        help_angle_offset
                    ]
                    print(f"[RESCUE] Calculated help_angles: {help_angles}")

                    _servo_setup(
                        rescue_servo,
                        help_angles,
                        servo_pins
                    )
                    print(f"[RESCUE] Waiting for servo movement ({servo_wait_time}s)...")
                    time.sleep(
                        servo_wait_time
                    )
                    help_mode = False
                    print(f"[STATE] help_mode set to False.")
                else:
                    print("[RESCUE] help_mode is False. Servos already set.")

                ##################################
                # 救助動作
                ##################################
                print("[RESCUE] Entering rescue action loop.")
                rescue_loop_count = 0
                while (
                    not stop_event.is_set()
                    and
                    camera_client.loop_running
                ):
                    rescue_loop_count += 1
                    # ログが流れすぎないよう、最初は必ず、その後は10回に1回表示
                    if rescue_loop_count == 1 or rescue_loop_count % 10 == 0:
                        print(f"[RESCUE] Executing help_damiyan()... (Loop count: {rescue_loop_count})")
                    
                    yolo_motor.help_damiyan()
                    time.sleep(
                        help_sleep_time
                    )
                print(f"[RESCUE] Exited rescue action loop. (Total iterations: {rescue_loop_count})")

        print(
            "[INFO] semi_auto_run finished."
        )

    except RuntimeError as e:
        print(
            "[ERROR]",
            e
        )

    except Exception as e:
        print(
            "[FATAL]",
            e
        )

    finally:
        print(
            "[INFO] semi_auto_run cleanup."
        )

        try:
            print("[CLEANUP] Stopping motors...")
            yolo_motor.stop()
            print("[CLEANUP] Motors stopped.")
        except:
            print("[CLEANUP] Error stopping motors.")
            pass

        try:
            print(f"[CLEANUP] Resetting servos to normal angles: {normal_angles}")
            _servo_setup(
                rescue_servo,
                normal_angles,
                servo_pins
            )
            print("[CLEANUP] Servos reset.")
        except:
            print("[CLEANUP] Error resetting servos.")
            pass

        print("[CLEANUP] Closing OpenCV windows...")
        cv2.destroyAllWindows()
        print("[CLEANUP] Windows closed.")

        print(
            "[INFO] semi_auto_run end."
        )