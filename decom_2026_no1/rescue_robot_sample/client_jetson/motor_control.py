import Adafruit_PCA9685
import Jetson.GPIO as GPIO
import time
import numpy as np
from typing import Optional, Callable
import threading
# from .yolo_inference import YOLOInference
from .yolo_inference_onnx import YOLOInferenceONNX

def pwm_setup(busnum=1) -> Adafruit_PCA9685.PCA9685:
    """
    PCA9685 PWMコントローラの初期化を行う。
    
    Returns:
        pwm: 初期化済みのPCA9685オブジェクト。PWM制御に使用。
    """
    pwm = Adafruit_PCA9685.PCA9685(busnum=busnum)
    pwm.set_pwm_freq(60)  # PWM周波数を60Hzに設定
    return pwm

class DCMotor:
    """
    DCモーター制御クラス。
    PCA9685でPWM制御しつつ、JetsonのGPIOで回転方向を制御する。
    """
    def __init__(self, pwm: Adafruit_PCA9685.PCA9685):
        """
        Args:
            pwm: pwm_setup()で作成したPCA9685オブジェクト
        """
        self.pwm = pwm
        try:
            GPIO.setmode(GPIO.BOARD)
        except RuntimeError:
            pass

    def pca_setup(self, pca_pin: int):
        """
        PWMを初期化する。
        pca_pin: PCA9685に接続するチャンネル番号
        """
        self.pwm.set_pwm(pca_pin, 0, 0)

    def gpio_setup(self, do_pin: int):
        '''
        GPIOピンを出力モードに設定する
        do_pin: JetsonのGPIOピン番号（BOARD番号）
        '''
        GPIO.setup(do_pin, GPIO.OUT)

    # def cleanup(self):
    #     """
    #     GPIOの使用を終了し、リソースを解放する。
    #     """
    #     GPIO.cleanup()

    def all_stop(self, pca_pins: list):
        for pin in pca_pins:
            self.pwm.set_pwm(pin, 0, 0)

    def motor_control(self, pca_pin: int, do_pin: int, duty: float, forward=True, axis=1.0):
        """
        モーターの回転制御を行う。
        
        Args:
            duty: PWMのデューティ比（0～4095）
            forward: Trueなら正転、Falseなら逆転
        """
        duty = int(duty) * axis
        if duty >= 0 and forward:
            forward = True
        elif duty < 0 or not forward:
            duty = abs(duty)
            forward = False
        duty = int(duty)
        self.pwm.set_pwm(pca_pin, 0, duty)
        GPIO.output(do_pin, GPIO.HIGH if forward else GPIO.LOW)

    def two_wheel_suspention(self, pca_pin: list, do_pin: list, duty: list, axes: list):
        for i in range(2):

            # 中央付近のデッドゾーン
            if abs(axes[i]) < 0.2:
                self.pwm.set_pwm(pca_pin[i], 0, 0)
                GPIO.output(do_pin[i], GPIO.LOW)
                continue

            # 方向判定
            forward = axes[i] > 0
            backward = axes[i] < 0

            # duty 計算（絶対値）
            out = int(duty[i] * abs(axes[i]))

            # PWM 出力
            self.pwm.set_pwm(pca_pin[i], 0, out)

            # 方向ピン
            if forward:
                GPIO.output(do_pin[i], GPIO.HIGH)
            elif backward:
                GPIO.output(do_pin[i], GPIO.LOW)

    def belt(self, pca_pin: list, do_pin: list, duty: list, controller: list):
        forward = True
        if controller[0] == 1 or controller[2] == 1:
            forward = True
        elif controller[1] == 1 or controller[3] == 1:
            forward = False
        if controller[0] == 1 or controller[1] == 1:
            self.pwm.set_pwm(pca_pin[0], 0, duty[0])
            GPIO.output(do_pin[0], GPIO.HIGH if forward else GPIO.LOW)
        elif controller[2] == 1 or controller[3] == 1:
            self.pwm.set_pwm(pca_pin[1], 0, duty[1])
            GPIO.output(do_pin[1], GPIO.HIGH if forward else GPIO.LOW)
        else:
            for pin in pca_pin:
                self.pwm.set_pwm(pin, 0, 0)

class ServoMotor:
    """
    サーボモーター制御クラス。
    PCA9685でPWM制御して角度を設定する。
    """

    def __init__(self, pwm):
        self.pwm = pwm

    def setup(self, pca_pin: int, angle: int):
        self.pwm.set_pwm(pca_pin, 0, angle)

    def servo_control(
        self,
        pca_pin,
        max_angle,
        min_angle,
        current_angle,
        delta,
        control
    ):

        new_angle = current_angle

        active = False
        direction = 1

        if isinstance(control, float):

            if control > 0.15:
                active = True
                direction = 1

            elif control < -0.15:
                active = True
                direction = -1

        elif isinstance(control, int):

            if control == 1:
                active = True

        elif isinstance(control, list) and len(control) == 2:

            if control[0] == 1:
                active = True
                direction = 1

            elif control[1] == 1:
                active = True
                direction = -1

        if active:
            new_angle += delta * direction

        new_angle = max(
            min_angle,
            min(max_angle, new_angle)
        )

        self.pwm.set_pwm(pca_pin, 0, int(new_angle))

        return int(new_angle)
    
    def servo_hat_control(self, pca_pin, max_angle, min_angle, normal_angle, delta, hat):
        if type(hat) == list:
            hat = hat[0]
        if hat == 0:
            self.pwm.set_pwm(pca_pin, 0, normal_angle)
            return normal_angle

        direction = delta if hat > 0 else -delta
        new_angle = normal_angle + direction
        new_angle = max(min_angle, min(max_angle, new_angle))

        self.pwm.set_pwm(pca_pin, 0, new_angle)
        return new_angle

    def servo_buttons_control(
        self,
        pca_pin: int,
        max_angle: int,
        min_angle: int,
        normal_angle: int,
        delta: int,
        buttons
    ):
        """
        [増加ボタン, 減少ボタン] を想定
        増加ボタン=[button1, button2]として、このようにしたときは両者が1になるときに増加ボタンを1とみなすことを想定
        """

        new_angle = normal_angle

        if isinstance(buttons, list) and len(buttons) == 2:
            if buttons[0] == 1:
                new_angle = self.servo_control(
                    pca_pin,
                    max_angle,
                    min_angle,
                    new_angle,
                    delta,
                    buttons[0]
                )
            elif buttons[1] == 1:
                new_angle = self.servo_control(
                    pca_pin,
                    max_angle,
                    min_angle,
                    new_angle,
                    -delta,
                    buttons[1]
                )

        elif isinstance(buttons, int):
            new_angle = self.servo_control(
                pca_pin,
                max_angle,
                min_angle,
                new_angle,
                delta,
                buttons
            )

        return new_angle
    
class YOLOMotor:

    def __init__(
            self,
            omni_drive,
            rescue_motor,
            pwm,
            normal_angles=[478,100],
            belt_pca=[4,5],
            belt_gpio=[21,23],
            servo_pins=[6,7]
    ):

        self.omni_drive = omni_drive
        self.rescue_motor = rescue_motor
        self.pwm = pwm

        self.normal_angles = normal_angles

        self.belt_pca = belt_pca
        self.belt_gpio = belt_gpio
        self.servo_pins = servo_pins

        self.max_pwm = 4095
        self.late_speed = 0.3

        self.center_x = 320
        self.CONF_THRESHOLD = 0.6
        self.DEADZONE = 50

    ########################################################
    # ベルト
    ########################################################

    def belt(self, direction):

        if direction == 'p':

            for pca_pin, gpio_pin in zip(
                    self.belt_pca,
                    self.belt_gpio):

                self.rescue_motor.motor_control(
                    pca_pin,
                    gpio_pin,
                    self.max_pwm,
                    forward=False
                )

        elif direction == 'n':

            for pca_pin, gpio_pin in zip(
                    self.belt_pca,
                    self.belt_gpio):

                self.rescue_motor.motor_control(
                    pca_pin,
                    gpio_pin,
                    self.max_pwm,
                    forward=True
                )

        else:

            self.belt_stop()


    def belt_stop(self):

        for pca_pin, gpio_pin in zip(
                self.belt_pca,
                self.belt_gpio):

            self.rescue_motor.motor_control(
                pca_pin,
                gpio_pin,
                0
            )


    ########################################################
    # ベルト上下
    ########################################################

    def belt_up(self):

        self.pwm.set_pwm(
            self.servo_pins[0],
            0,
            self.normal_angles[0]
        )

        self.pwm.set_pwm(
            self.servo_pins[1],
            0,
            self.normal_angles[1]
        )


    def belt_down(
            self,
            help_angle_offset=55):

        help_angles = [
            self.normal_angles[0]-help_angle_offset,
            self.normal_angles[1]+help_angle_offset
        ]

        self.pwm.set_pwm(
            self.servo_pins[0],
            0,
            help_angles[0]
        )

        self.pwm.set_pwm(
            self.servo_pins[1],
            0,
            help_angles[1]
        )


    ########################################################
    # ダミヤン探索
    ########################################################

    def search_damiyan(
            self,
            direction,
            speed=0.2):

        if direction == "left":

            self.omni_drive.drive(
                vx=0,
                vy=0,
                vz=speed
            )

        elif direction == "right":

            self.omni_drive.drive(
                vx=0,
                vy=0,
                vz=-speed
            )

        elif direction in ["stop","found_stop"]:

            self.omni_drive.stop()


    ########################################################
    # 救助
    ########################################################

    def help_damiyan(self):

        self.belt('p')

        self.omni_drive.drive(
            vx=self.late_speed,
            vy=0,
            vz=0
        )


    ########################################################
    # 停止
    ########################################################

    def stop(self):

        self.omni_drive.stop()

        self.belt_stop()

        self.belt_up()
        
class StepperMotor:
    """
    ステッピングモーター制御クラス。
    Jetson Nano の GPIO ピンを直接使用してステップパルスを生成する。
    
    対応ドライバー：
        - A4988
        - DRV8825
        - TB6600
        - TMC2208/2209 (UART 設定なしの場合)
    """
    
    def __init__(self, step_pin: int, dir_pin: int, enable_pin: Optional[int] = None,
                 microstep_pins: Optional[list] = None, steps_per_rev: int = 200):
        """
        Args:
            step_pin: STEP ピンの GPIO 番号（BOARD 番号）
            dir_pin: DIR ピンの GPIO 番号（BOARD 番号）
            enable_pin: ENABLE ピンの GPIO 番号（BOARD 番号、オプション）
            microstep_pins: マイクロステップ設定ピンのリスト [MS1, MS2, MS3]（オプション）
            steps_per_rev: 1 回転あたりのステップ数（フルステップ時）
        """
        self.step_pin = step_pin
        self.dir_pin = dir_pin
        self.enable_pin = enable_pin
        self.microstep_pins = microstep_pins or []
        self.steps_per_rev = steps_per_rev
        
        # 現在のマイクロステップ倍率（1, 2, 4, 8, 16 など）
        self.microstep_ratio = 1
        
        # 現在の位置（ステップ数、正方向をプラス）
        self.current_position = 0
        
        # 実行中のスレッド
        self._thread: Optional[threading.Thread] = None
        self._stop_flag = False

        self.effective_steps_per_rev = steps_per_rev
        
        # GPIO 初期化
        try:
            GPIO.setmode(GPIO.BOARD)
        except RuntimeError:
            pass
        
        # ピン設定
        GPIO.setup(self.step_pin, GPIO.OUT)
        GPIO.setup(self.dir_pin, GPIO.OUT)
        GPIO.output(self.step_pin, GPIO.LOW)
        GPIO.output(self.dir_pin, GPIO.HIGH)
        
        if self.enable_pin:
            GPIO.setup(self.enable_pin, GPIO.OUT)
            self.enable()  # デフォルトは有効
        
        if self.microstep_pins:
            for pin in self.microstep_pins:
                GPIO.setup(pin, GPIO.OUT)
            self.set_microstep(1)  # デフォルトはフルステップ
    
    def enable(self):
        """
        モータードライバーを有効にする（ENABLE ピンが LOW の場合）
        """
        if self.enable_pin:
            GPIO.output(self.enable_pin, GPIO.LOW)
    
    def disable(self):
        """
        モータードライバーを無効にする（ENABLE ピンが HIGH の場合）
        無効時はモーターの保持トルクがなくなる
        """
        if self.enable_pin:
            GPIO.output(self.enable_pin, GPIO.HIGH)
    
    def set_microstep(self, ratio: int):
        """
        マイクロステップ倍率を設定する。
        
        Args:
            ratio: 1, 2, 4, 8, 16 などの倍率
        """
        self.microstep_ratio = ratio
        
        # A4988/DRV8825 の場合の MS ピン設定例
        # MS1, MS2, MS3 の組み合わせで倍率を変更
        microstep_config = {
            1:  [GPIO.LOW, GPIO.LOW, GPIO.LOW],   # フルステップ
            2:  [GPIO.HIGH, GPIO.LOW, GPIO.LOW],  # ハーフステップ
            4:  [GPIO.LOW, GPIO.HIGH, GPIO.LOW],  # 1/4 ステップ
            8:  [GPIO.HIGH, GPIO.HIGH, GPIO.LOW], # 1/8 ステップ
            16: [GPIO.HIGH, GPIO.HIGH, GPIO.HIGH] # 1/16 ステップ
        }
        
        if self.microstep_pins and ratio in microstep_config:
            config = microstep_config[ratio]
            for i, pin in enumerate(self.microstep_pins):
                if i < len(config):
                    GPIO.output(pin, config[i])
        
        # 実効ステップ数を更新
        self.effective_steps_per_rev = self.steps_per_rev * ratio
    
    def set_direction(self, clockwise: bool):
        """
        回転方向を設定する。
        
        Args:
            clockwise: True で時計回り、False で反時計回り
        """
        GPIO.output(self.dir_pin, GPIO.HIGH if clockwise else GPIO.LOW)
    
    def _step_pulse(self):
        """
        1 ステップのパルスを生成する。
        """
        GPIO.output(self.step_pin, GPIO.HIGH)
        time.sleep(0.0005)  # 0.5ms のパルス幅（ドライバー仕様に合わせて調整）
        GPIO.output(self.step_pin, GPIO.LOW)
        time.sleep(0.0005)  # 0.5ms のインターバル
    
    def step(self, steps: int, speed: float = 100.0, blocking: bool = True):
        """
        指定ステップ数移動する。
        
        Args:
            steps: 移動ステップ数（正：正方向、負：逆方向）
            speed: 速度（steps per second）
            blocking: True で完了まで待機、False でバックグラウンド実行
        """
        if steps == 0:
            return
        
        # 方向設定
        clockwise = steps > 0
        self.set_direction(clockwise)
        
        steps = abs(steps)
        delay = 1.0 / speed if speed > 0 else 0.001
        
        if blocking:
            for _ in range(steps):
                self._step_pulse()
                time.sleep(delay)
            self.current_position += steps if clockwise else -steps
        else:
            # バックグラウンドスレッドで実行
            self._stop_flag = False
            self._thread = threading.Thread(
                target=self._step_async,
                args=(steps, delay, clockwise)
            )
            self._thread.start()
    
    def _step_async(self, steps: int, delay: float, clockwise: bool):
        """
        非同期ステップ実行（内部用）
        """
        for i in range(steps):
            if self._stop_flag:
                break
            self._step_pulse()
            time.sleep(delay)
        
        if not self._stop_flag:
            self.current_position += steps if clockwise else -steps
    
    def stop(self):
        """
        実行中のステップ動作を停止する。
        """
        self._stop_flag = True
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
    
    def move_to_position(self, target_position: int, speed: float = 100.0, blocking: bool = True):
        """
        目標位置まで移動する（絶対座標）。
        
        Args:
            target_position: 目標位置（ステップ数）
            speed: 速度（steps per second）
            blocking: True で完了まで待機
        """
        delta = target_position - self.current_position
        self.step(delta, speed, blocking)
    
    def rotate(self, revolutions: float, speed: float = 1.0, blocking: bool = True):
        """
        指定回転数だけ回転する。
        
        Args:
            revolutions: 回転数（正：時計回り、負：反時計回り）
            speed: 回転速度（revolutions per second）
            blocking: True で完了まで待機
        """
        steps = int(revolutions * self.effective_steps_per_rev)
        step_speed = speed * self.effective_steps_per_rev
        self.step(steps, step_speed, blocking)
    
    def get_position(self) -> int:
        """
        現在の位置（ステップ数）を取得する。
        """
        return self.current_position
    
    def reset_position(self, position: int = 0):
        """
        現在位置をリセットする。
        """
        self.current_position = position
    
    def get_angle(self) -> float:
        """
        現在の角度（度）を取得する。
        """
        return (self.current_position / self.effective_steps_per_rev) * 360.0
    
    def move_to_angle(self, angle: float, speed: float = 1.0, blocking: bool = True):
        """
        目標角度まで移動する。
        
        Args:
            angle: 目標角度（度）
            speed: 回転速度（revolutions per second）
            blocking: True で完了まで待機
        """
        target_steps = int((angle / 360.0) * self.effective_steps_per_rev)
        self.move_to_position(target_steps, speed * self.effective_steps_per_rev, blocking)
    
    def cleanup(self):
        """
        GPIO の使用を終了し、リソースを解放する。
        """
        self.stop()
        self.disable()
        # ピンのクリーンアップは全体の GPIO.cleanup() に任せる


class StepperController:
    """
    複数のステッピングモーターを統合制御するクラス。
    """
    
    def __init__(self, motors: dict):
        """
        Args:
            motors: モーター辞書
                例：{
                    'x': StepperMotor(...),
                    'y': StepperMotor(...),
                    'z': StepperMotor(...)
                }
        """
        self.motors = motors
    
    def move_all(self, positions: dict, speed: float = 100.0, blocking: bool = True):
        """
        複数のモーターを同時に移動する。
        
        Args:
            positions: 各モーターの目標位置
                例：{'x': 1000, 'y': 500, 'z': 200}
            speed: 速度（steps per second）
            blocking: True で完了まで待機
        """
        threads = []

        for name, target_pos in positions.items():

            if name not in self.motors:
                continue

            motor = self.motors[name]

            t = threading.Thread(
                target=motor.move_to_position,
                args=(target_pos, speed, True)
            )

            t.start()

            threads.append(t)

        if blocking:

            for t in threads:
                t.join()
    
    def home_all(self, speed: float = 50.0):
        """
        全モーターをホームポジション（0）に戻す。
        """
        for motor in self.motors.values():
            motor.move_to_position(0, speed, blocking=True)
    
    def stop_all(self):
        """
        全モーターを停止する。
        """
        for motor in self.motors.values():
            motor.stop()
    
    # def cleanup(self):
    #     """
    #     全モーターのクリーンアップを行う。
    #     """
    #     for motor in self.motors.values():
    #         motor.cleanup()

class MecanumControl:
    """
    メカナムホイール制御クラス。
    4 輪の DC モーターを独立制御し、全方向移動（前後、左右、回転）を実現する。
    
    座標系の定義:
        vx: 前後 (Forward/Backward)  +1.0 で前進
        vy: 左右 (Strafe Left/Right) +1.0 で左横移動
        vz: 回転 (Rotation)          +1.0 で左回転 (CCW)
    
    車輪配置の定義 (標準的な X 配置):
        FL (Front-Left)  |  FR (Front-Right)
        -----------------+------------------
        RL (Rear-Left)   |  RR (Rear-Right)
    """
    def __init__(self, pwm: Adafruit_PCA9685.PCA9685, pins: dict):
        """
        Args:
            pwm: pwm_setup() で作成した PCA9685 オブジェクト
            pins: 各モーターのピン設定を含む辞書
                  例：{
                    'fl': {'pca': 0, 'gpio': 11}, # 左前
                    'fr': {'pca': 1, 'gpio': 13}, # 右前
                    'rl': {'pca': 2, 'gpio': 15}, # 左後
                    'rr': {'pca': 3, 'gpio': 16}  # 右後
                  }
        """
        self.pwm = pwm
        self.pins = pins
        self.max_pwm = 4095
        self.dead_zone = 0.1  # 入力のデッドゾーン
        
        # GPIO のモード設定（既に設定済みの場合はエラーを無視）
        try:
            GPIO.setmode(GPIO.BOARD)
        except RuntimeError:
            pass # 既に setmode が呼ばれている場合は無視

        # 全ピンを出力設定に初期化
        for wheel in self.pins.values():
            GPIO.setup(wheel['gpio'], GPIO.OUT)
            self.pwm.set_pwm(wheel['pca'], 0, 0)

    def _apply_dead_zone(self, value: float) -> float:
        """
        入力のデッドゾーン処理を行う。
        """
        if abs(value) < self.dead_zone:
            return 0.0
        return value

    def _normalize_inputs(self, vx: float, vy: float, vz: float) -> tuple:
        """
        入力値の正規化およびデッドゾーン適用を行う。
        合成後の値が 1.0 を超えないようにスケーリングする。
        """
        # デッドゾーン適用
        vx = self._apply_dead_zone(vx)
        vy = self._apply_dead_zone(vy)
        vz = self._apply_dead_zone(vz)

        # メカナム運動学計算 (標準 X 配置)
        fl = vx - vy - vz
        fr = vx + vy + vz
        rl = vx + vy - vz
        rr = vx - vy + vz

        # 最大値の取得（正規化用）
        max_val = max(abs(fl), abs(fr), abs(rl), abs(rr))

        # 1.0 を超える場合はスケーリング
        if max_val > 1.0:
            fl /= max_val
            fr /= max_val
            rl /= max_val
            rr /= max_val

        return fl, fr, rl, rr

    def _set_motor(self, pca_pin: int, gpio_pin: int, power: float):
        """
        個別のモーターに PWM と方向信号を出力する。
        
        Args:
            power: -1.0 (全後退) 〜 1.0 (全前進)
        """
        # 絶対値を PWM デューティに変換
        duty = int(abs(power) * self.max_pwm)
        
        # 方向判定 (正：HIGH, 負：LOW)
        direction = GPIO.HIGH if power >= 0 else GPIO.LOW

        # 出力
        self.pwm.set_pwm(pca_pin, 0, duty)
        GPIO.output(gpio_pin, direction)

    def drive(self, vx: float, vy: float, vz: float):
        """
        メカナム駆動を行う。
        
        Args:
            vx: 前後移動 (-1.0 〜 1.0)
            vy: 左右移動 (-1.0 〜 1.0)
            vz: 旋回 (-1.0 〜 1.0)
        """
        fl, fr, rl, rr = self._normalize_inputs(vx, vy, vz)

        self._set_motor(self.pins['fl']['pca'], self.pins['fl']['gpio'], fl)
        self._set_motor(self.pins['fr']['pca'], self.pins['fr']['gpio'], fr)
        self._set_motor(self.pins['rl']['pca'], self.pins['rl']['gpio'], rl)
        self._set_motor(self.pins['rr']['pca'], self.pins['rr']['gpio'], rr)

    def stop(self):
        """
        全モーターを停止する。
        """
        for wheel in self.pins.values():
            self.pwm.set_pwm(wheel['pca'], 0, 0)
            GPIO.output(wheel['gpio'], GPIO.LOW)

    # def cleanup(self):
    #     """
    #     GPIO の使用を終了し、リソースを解放する。
    #     """
    #     self.stop()
    #     GPIO.cleanup()

class OmniControl:
    """
    オムニホイール制御クラス。
    3 輪または 4 輪のオムニホイールを独立制御し、全方向移動を実現する。
    
    座標系の定義:
        vx: 前後 (Forward/Backward)  +1.0 で前進
        vy: 左右 (Strafe Left/Right) +1.0 で左横移動
        vz: 回転 (Rotation)          +1.0 で左回転 (CCW)
    
    3 輪配置の定義 (三角形配置):
              Wheel 1 (Front)
                 / \
                /   \
               /     \
    Wheel 2 --------- Wheel 3
    (Back-Left)       (Back-Right)
    
    4 輪配置の定義 (X 配置):
        FL (Front-Left)  |  FR (Front-Right)
        -----------------+------------------
        RL (Rear-Left)   |  RR (Rear-Right)
    """
    def __init__(self, pwm: Adafruit_PCA9685.PCA9685, pins: dict, wheel_type: str = '3wheel'):
        """
        Args:
            pwm: pwm_setup() で作成した PCA9685 オブジェクト
            pins: 各モーターのピン設定を含む辞書
            wheel_type: '3wheel' または '4wheel'
            
            3wheel 例：
                {
                    'w1': {'pca': 0, 'gpio': 11},  # 前
                    'w2': {'pca': 1, 'gpio': 13},  # 左後
                    'w3': {'pca': 2, 'gpio': 15}   # 右後
                }
            
            4wheel 例：
                {
                    'fl': {'pca': 0, 'gpio': 11},  # 左前
                    'fr': {'pca': 1, 'gpio': 13},  # 右前
                    'rl': {'pca': 2, 'gpio': 15},  # 左後
                    'rr': {'pca': 3, 'gpio': 16}   # 右後
                }
        """
        self.pwm = pwm
        self.pins = pins
        self.wheel_type = wheel_type
        self.max_pwm = 4095
        self.dead_zone = 0.1  # 入力のデッドゾーン
        
        # GPIO のモード設定（既に設定済みの場合はエラーを無視）
        try:
            GPIO.setmode(GPIO.BOARD)
        except RuntimeError:
            pass

        # 全ピンを出力設定に初期化
        for wheel in self.pins.values():
            GPIO.setup(wheel['gpio'], GPIO.OUT)
            self.pwm.set_pwm(wheel['pca'], 0, 0)

    def _apply_dead_zone(self, value: float) -> float:
        """
        入力のデッドゾーン処理を行う。
        """
        if abs(value) < self.dead_zone:
            return 0.0
        return value

    def _calculate_3wheel(self, vx: float, vy: float, vz: float) -> tuple:
        """
        3 輪オムニホイールの運動学計算。
        各ホイールは 120 度ずつ配置。
        
        Returns:
            (w1, w2, w3) の出力パワー (-1.0 〜 1.0)
        """
        # 3 輪オムニの運動学行列
        # 前ホイール (w1): 0 度
        # 左後ホイール (w2): 120 度
        # 右後ホイール (w3): 240 度
        
        w1 = vx * 1.0 + vy * 0.0 - vz * 1.0
        w2 = vx * (-0.5) + vy * (0.866) - vz * 1.0  # cos(120°), sin(120°)
        w3 = vx * (-0.5) + vy * (-0.866) - vz * 1.0  # cos(240°), sin(240°)
        
        return w1, w2, w3

    def _calculate_4wheel(self, vx: float, vy: float, vz: float) -> tuple:
        """
        4 輪オムニホイールの運動学計算 (X 配置)。
        メカナムと同様の計算式。
        
        Returns:
            (fl, fr, rl, rr) の出力パワー (-1.0 〜 1.0)
        """
        fl = vx - vy - vz
        fr = vx + vy + vz
        rl = vx + vy - vz
        rr = vx - vy + vz
        
        return fl, fr, rl, rr

    def _normalize_outputs(self, *outputs) -> tuple:
        """
        出力値の正規化を行う。
        最大値が 1.0 を超えないようにスケーリングする。
        """
        max_val = max(abs(o) for o in outputs)
        
        if max_val > 1.0:
            return tuple(o / max_val for o in outputs)
        return outputs

    def _set_motor(self, pca_pin: int, gpio_pin: int, power: float):
        """
        個別のモーターに PWM と方向信号を出力する。
        
        Args:
            power: -1.0 (全後退) 〜 1.0 (全前進)
        """
        # 絶対値を PWM デューティに変換
        duty = int(abs(power) * self.max_pwm)
        
        # 方向判定 (正：HIGH, 負：LOW)
        direction = GPIO.HIGH if power >= 0 else GPIO.LOW

        # 出力
        self.pwm.set_pwm(pca_pin, 0, duty)
        GPIO.output(gpio_pin, direction)

    def drive(self, vx: float, vy: float, vz: float):
        """
        オムニホイール駆動を行う。
        
        Args:
            vx: 前後移動 (-1.0 〜 1.0)
            vy: 左右移動 (-1.0 〜 1.0)
            vz: 旋回 (-1.0 〜 1.0)
        """
        # デッドゾーン適用
        vx = self._apply_dead_zone(vx)
        vy = self._apply_dead_zone(vy)
        vz = self._apply_dead_zone(vz)

        # 車輪タイプに応じて計算
        if self.wheel_type == '3wheel':
            w1, w2, w3 = self._calculate_3wheel(vx, vy, vz)
            w1, w2, w3 = self._normalize_outputs(w1, w2, w3)
            
            self._set_motor(self.pins['w1']['pca'], self.pins['w1']['gpio'], w1)
            self._set_motor(self.pins['w2']['pca'], self.pins['w2']['gpio'], w2)
            self._set_motor(self.pins['w3']['pca'], self.pins['w3']['gpio'], w3)
            
        elif self.wheel_type == '4wheel':
            fl, fr, rl, rr = self._calculate_4wheel(vx, vy, vz)
            fl, fr, rl, rr = self._normalize_outputs(fl, fr, rl, rr)
            
            self._set_motor(self.pins['fl']['pca'], self.pins['fl']['gpio'], fl)
            self._set_motor(self.pins['fr']['pca'], self.pins['fr']['gpio'], fr)
            self._set_motor(self.pins['rl']['pca'], self.pins['rl']['gpio'], rl)
            self._set_motor(self.pins['rr']['pca'], self.pins['rr']['gpio'], rr)

    def stop(self):
        """
        全モーターを停止する。
        """
        for wheel in self.pins.values():
            self.pwm.set_pwm(wheel['pca'], 0, 0)
            GPIO.output(wheel['gpio'], GPIO.LOW)

    # def cleanup(self):
    #     """
    #     GPIO の使用を終了し、リソースを解放する。
    #     """
    #     self.stop()
    #     GPIO.cleanup()

def cleanup():
    GPIO.cleanup()