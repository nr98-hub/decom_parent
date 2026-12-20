from .automatic_yolo import semi_auto_run
from .client_main import run

if __name__ == '__main__':
    # semi_auto_run(
    #     server_ip='192.168.6.100',
    #     model_path='best_2.onnx',
    #     conf_threshold=0.3,
    #     deadzone=50,
    #     center_x=320,
    #     search_speed=0.2,
    #     normal_angles=[478, 100],
    #     servo_pins=[5, 6],
    #     pca_motor_count=5,
    #     gpio_pins=[23, 21, 19, 15, 13],
    #     help_sleep_time=0.05,
    #     servo_wait_time=1,
    #     help_angle_offset=55
    # )
    run()