# ============================================================
# duty_cycle が 12bit (0-4095) → 16bit (0-65535) に変わる
# BOARDピン番号は "BOARD{n}" 形式で指定
#
# 必要なパッケージ:
# pip install adafruit-blinka adafruit-circuitpython-pca9685 gpiozero lgpio
#
# 事前準備:
# sudo raspi-config → Interface Options → I2C → Enable
# ============================================================

import board
import busio
from adafruit_pca9685 import PCA9685
from gpiozero import DigitalOutputDevice

# ===== 定数 =====
# adafruit-circuitpython-pca9685 は 16bit (0-65535) を使用する
MAX_DUTY = 65535

# ===== PCA9685 初期化 =====
# board.SCL / board.SDA は RPi4 の I2C-1 (物理ピン5/3) に対応
_i2c = busio.I2C(board.SCL, board.SDA)
PWM = PCA9685(_i2c)
PWM.frequency = 60  # PWM周波数を60Hzに設定


def gpio_setmode():
    """
    gpiozero では全体的なモード設定は不要。
    server_main.py との後方互換のために残す (何もしない)。
    """
    pass

# ==============================================================
# 親クラス
# ==============================================================
class Motor:
    """
    DCMotor / ServoMotor 共通の基底クラス。

    共通インターフェース:
      signal        : 外部から書き換えて制御値を渡す
      control()     : 制御を実行する (サブクラスでオーバーライド)
      stop()        : モーターを停止する (サブクラスでオーバーライド)
      cleanup()     : リソースを解放する (デフォルトは stop() を呼ぶだけ)
      pca_setup()   : PCA9685チャンネルを初期化する

    メインループでの統一的な使い方:
        for actuator in all_actuators.values():
            actuator.cleanup()
    """

    def __init__(self, pca_pin: int):
        self.pca_pin = pca_pin
        self.signal = 0

    def pca_setup(self, initial_value: int = 0):
        """PCA9685チャンネルを初期値で初期化する"""
        PWM.channels[self.pca_pin].duty_cycle = initial_value

    def control(self):
        raise NotImplementedError(f"{type(self).__name__}.control() は未実装です")

    def stop(self):
        raise NotImplementedError(f"{type(self).__name__}.stop() は未実装です")

    def cleanup(self):
        """デフォルトのクリーンアップ: 停止のみ"""
        self.stop()

# ==============================================================
# DCモータークラス
# ==============================================================
class DCMotor(Motor):
    def __init__(self,
                 dir_pin: int,
                 pca_pin: int,
                 v_out: float,
                 v_in: float = 13.2,
                 normal: bool = True,
                 accel_step: float = 0.25,
                 limit: float = 1.0,
                 signal: float = 0.0,
                 ):
        """
        dir_pin    : RPi物理ピン番号 (BOARDピン番号)
        pca_pin    : PCA9685のチャンネル番号
        v_out      : 出力電圧 (モーター定格電圧)
        v_in       : 入力電圧
        normal     : モーターとコントローラーの入力を合わせる (True / False)
        accel_step : 加速度 (1ステップあたりの変化量)
        limit      : 出力へのリアルタイム倍率 (0.0 ~ 1.0)。電圧上限(limit_duty)とは独立に、
                     signal由来のduty値へ都度掛け合わされる (例: コントローラー側の速度制限に使用)
        signal     : モーターへの指令値 (-1.0 ~ 1.0)
        """
        super().__init__(pca_pin)
        self.dir_pin = dir_pin
        self.normal = normal
        self.accel_step = accel_step
        self.signal = signal
        self.limit = limit

        self.current_signal = 0.0

        # 状態保存用の変数 (-1 は「未設定」を示すセンチネル値)
        self.prev_duty = -1
        self.prev_direction: bool | int = -1

        # Duty比の上限値 (電圧制限)
        self.limit_duty = int(MAX_DUTY * v_out / v_in)

        # ===== デバイス初期化 =====
        self.gpio_device: DigitalOutputDevice | None = None
        self.gpio_setup()
        self.pca_setup()

    # ----- セットアップ / クリーンアップ -----

    def gpio_setup(self):
        """
        gpiozero の DigitalOutputDevice でGPIOピンを出力として設定する。
        BOARDピン番号は "BOARD{n}" 形式で指定 (gpiozero が BCM に自動変換する)。
        """
        self.gpio_device = DigitalOutputDevice(f"BOARD{self.dir_pin}")

    def gpio_cleanup(self):
        """モーターを停止し、GPIOリソースを解放する"""
        self.motor_stop()
        if self.gpio_device is not None:
            self.gpio_device.close()

    def cleanup(self):
        """Motor基底クラスの cleanup をオーバーライド: GPIO解放まで行う"""
        self.gpio_cleanup()

    # ----- モーター制御 -----

    def motor_control(self):
        """
        モーターの回転制御。
        ソフトスタート・デッドゾーン処理を含む。
        メインループの中で毎回呼び出す。
        """
        # デッドゾーン + 最小出力マッピング
        target = 0.0
        deadzone = 0.1
        min_output = 0.3

        if abs(self.signal) > deadzone:
            magnitude = (
                min_output
                + (abs(self.signal) - deadzone)
                * (1.0 - min_output)
                / (1.0 - deadzone)
            )
            target = magnitude if self.signal > 0 else -magnitude

        # --- ソフトスタート (accel_step分だけ現在値を目標値に近づける) ---
        diff = target - self.current_signal
        if abs(diff) <= self.accel_step:
            self.current_signal = target
        else:
            self.current_signal += self.accel_step if diff > 0 else -self.accel_step

        # --- normal フラグでモーターの向きを調整 ---
        effective_signal = self.current_signal if self.normal else -self.current_signal

        # True = 正転 (HIGH), False = 逆転 (LOW)
        direction: bool = effective_signal >= 0
        duty = max(0, min(int(MAX_DUTY * abs(effective_signal) * self.limit), self.limit_duty))

        # --- 値が変化したときだけ物理デバイスへ出力 ---
        if duty != self.prev_duty:
            PWM.channels[self.pca_pin].duty_cycle = duty
            self.prev_duty = duty

        if direction != self.prev_direction:
            # gpiozero: value=True → HIGH、value=False → LOW
            self.gpio_device.value = direction
            self.prev_direction = direction

    def control(self):
        """Motor基底クラスの共通インターフェース"""
        self.motor_control()

    def motor_stop(self):
        """緊急停止: PWMを即座に0にしてソフトスタート状態もリセットする"""
        PWM.channels[self.pca_pin].duty_cycle = 0
        self.current_signal = 0.0
        self.prev_duty = 0

    def stop(self):
        """Motor基底クラスの共通インターフェース"""
        self.motor_stop()

# ==============================================================
# サーボモータークラス
# ==============================================================
class ServoMotor(Motor):
    """
    サーボモーター制御クラス。
    DCモーターと同様に signal を設定して control() で動かす。

    signal: 1  → current_angle += delta
            -1 → current_angle -= delta
            0  → 停止

    注意: duty_cycle は 16bit (0-65535) で指定する。
    旧ライブラリ (12bit) の値を使う場合は × 16 に変換すること。
    """

    def __init__(self,
                 pca_pin: int,
                 initial_angle: int,
                 min_angle: int,
                 max_angle: int,
                 delta: int = 5,
                 ):
        """
        pca_pin       : PCA9685のチャンネル番号
        initial_angle : 初期位置 (duty値: 16bit)
        min_angle     : 下限duty値
        max_angle     : 上限duty値
        delta         : 1ループあたりの移動量
        """
        super().__init__(pca_pin)
        self.current_angle = initial_angle
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.delta = delta
        self.signal = 0

        # 状態保存用 (-1 は「未設定」を示すセンチネル値)
        self.prev_angle = -1

        self.pca_setup(initial_angle)  # 初期位置へ移動

    def servo_control(self):
        """
        signal の値に応じて角度を更新し、モーターを動かす。
        メインループの中で毎回呼び出す。
        """
        if self.signal > 0:
            self.current_angle += self.delta
        elif self.signal < 0:
            self.current_angle -= self.delta

        # 上下限のクランプ
        self.current_angle = max(self.min_angle, min(self.max_angle, self.current_angle))

        # 変化があったときだけ I2C 通信を行う
        if self.current_angle != self.prev_angle:
            PWM.channels[self.pca_pin].duty_cycle = self.current_angle
            self.prev_angle = self.current_angle

    def control(self):
        """Motor基底クラスの共通インターフェース"""
        self.servo_control()

    def servo_stop(self):
        """PWM出力を停止 (脱力)"""
        PWM.channels[self.pca_pin].duty_cycle = 0
        self.prev_angle = 0

    def stop(self):
        """Motor基底クラスの共通インターフェース"""
        self.servo_stop()

    # cleanup() は Motor 基底クラスの実装 (self.stop() を呼ぶだけ) を使用