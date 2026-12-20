import Jetson.GPIO as GPIO
import time

class UltrasonicSensor():
    def __init__(self, TRIG, ECHO):
        self.__TRIG = TRIG 
        self.__ECHO = ECHO 
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD) # 物理ピン番号で指定
        GPIO.setup(self.__TRIG,GPIO.OUT)
        GPIO.setup(self.__ECHO,GPIO.IN)

    def getDistance(self):
        GPIO.output(self.__TRIG, GPIO.LOW)
        # TRIG = HIGH
        GPIO.output(self.__TRIG, True)
        # 0.01ms後に TRIG = LOW
        time.sleep(0.00001)        
        GPIO.output(self.__TRIG, False)

        signaloff=0
        signalon=0
        # 発射時間
        while GPIO.input(self.__ECHO) == 0:
            signaloff = time.time()
        # 到着時間
        while GPIO.input(self.__ECHO) == 1:
            signalon = time.time()
        # 距離計算
        return (signalon - signaloff) * 17000

    def __del__(self):
        GPIO.cleanup()

class RotaryEncoder:
    """
    2相インクリメンタルロータリーエンコーダ用クラス。

    A相・B相の状態変化から回転方向を判定し、
    パルス数（カウント）を管理する。

    GPIO番号は Jetson.GPIO の BOARD 番号を使用する。

    Args:
        pin_a:
            エンコーダA相を接続するGPIOピン
        pin_b:
            エンコーダB相を接続するGPIOピン
        pulses_per_revolution:
            1回転あたりのカウント数。
            エンコーダの仕様に合わせて設定する。
        pull_up:
            内部プルアップを使用するか。
            一般的なオープンコレクタ型ならTrue推奨。
    """

    def __init__(
        self,
        pin_a,
        pin_b,
        pulses_per_revolution=20,
        pull_up=True
    ):
        self.pin_a = pin_a
        self.pin_b = pin_b
        self.pulses_per_revolution = pulses_per_revolution

        self._count = 0
        self._lock = threading.Lock()

        # 前回のA/B状態
        self._last_state = 0

        # GPIO初期化
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)

        pull = GPIO.PUD_UP if pull_up else GPIO.PUD_DOWN

        GPIO.setup(self.pin_a, GPIO.IN, pull_up_down=pull)
        GPIO.setup(self.pin_b, GPIO.IN, pull_up_down=pull)

        # 初期状態取得
        a = GPIO.input(self.pin_a)
        b = GPIO.input(self.pin_b)

        self._last_state = (a << 1) | b

        # A相/B相の両方の変化を検出
        GPIO.add_event_detect(
            self.pin_a,
            GPIO.BOTH,
            callback=self._callback
        )

        GPIO.add_event_detect(
            self.pin_b,
            GPIO.BOTH,
            callback=self._callback
        )

    def _callback(self, channel):
        """
        A/B相の変化時に呼ばれるコールバック。

        4状態の遷移表を使って回転方向を判定する。
        """

        a = GPIO.input(self.pin_a)
        b = GPIO.input(self.pin_b)

        current_state = (a << 1) | b

        # 状態遷移テーブル
        #
        # 正転:
        # 00 -> 01 -> 11 -> 10 -> 00
        #
        # 逆転:
        # 00 -> 10 -> 11 -> 01 -> 00
        #
        transition = {
            # 正転
            (0b00, 0b01):  1,
            (0b01, 0b11):  1,
            (0b11, 0b10):  1,
            (0b10, 0b00):  1,

            # 逆転
            (0b00, 0b10): -1,
            (0b10, 0b11): -1,
            (0b11, 0b01): -1,
            (0b01, 0b00): -1,
        }

        delta = transition.get(
            (self._last_state, current_state),
            0
        )

        if delta != 0:
            with self._lock:
                self._count += delta

        self._last_state = current_state

    def get_count(self):
        """
        現在のカウント値を取得する。

        Returns:
            int: エンコーダの現在カウント
        """
        with self._lock:
            return self._count

    def reset(self, count=0):
        """
        カウント値をリセットする。

        Args:
            count: リセット後の値
        """
        with self._lock:
            self._count = count

    def get_angle(self):
        """
        現在の回転角度を取得する。

        Returns:
            float:
                0を基準とした回転角度[deg]
        """
        with self._lock:
            count = self._count

        return (
            count / self.pulses_per_revolution
        ) * 360.0

    def get_revolutions(self):
        """
        現在の回転量を回転数で取得する。

        Returns:
            float:
                回転数
        """
        with self._lock:
            count = self._count

        return count / self.pulses_per_revolution

    def cleanup(self):
        """
        エンコーダのGPIOイベント検出を解除する。
        """

        GPIO.remove_event_detect(self.pin_a)
        GPIO.remove_event_detect(self.pin_b)

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass