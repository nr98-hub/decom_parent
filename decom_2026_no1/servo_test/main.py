# ============================================================
# サーボをキーボードで操作するプログラム (テスト用)
# 通信機能は削除し、標準ライブラリ(termios/tty)でターミナルから
# キー入力を取得してローカルで動かす。pygame等の外部ライブラリは不要。
#
# 注意:
#   ターミナルは「押しっぱなし」を検知できないため、OSのキーリピートを
#   利用し、一定時間(KEY_TIMEOUT)入力が無ければ自動でsignalを0に戻す。
#   矢印キーはエスケープシーケンスになるため、ここでは単純な英数字キーを使用。
#
# サーボの追加・キーの変更は下の servo_configs / key_map を編集するだけでOK。
#
# 操作方法 (デフォルト):
#   W / S : camera サーボ
#   A / D : supply サーボ
#   E / R : test   サーボ (★仮のキー。自由に変更してください)
#   Q     : 終了
# ============================================================

from motor import gpio_setmode, ServoMotor
import sys
import tty
import termios
import select
import time


# ============================================================
# サーボ設定とキー割り当て (ここだけ編集すればOK)
#   servo_configs: [PCA9685のピン, 初期duty, 最小duty, 最大duty, 変化duty量]
#   key_map      : {サーボ名: (増加キー, 減少キー)}  ※小文字1文字で指定
# ============================================================
servo_configs = {
    "test1": [12, 8000, 4800, 12000, 80],  # 要調整
    "test2": [13, 8000, 4800, 12000, 80],
    "test3": [14, 8000, 4800, 14000, 80],  # ★3つ目: ピン番号・duty値は要変更
}

key_map = {
    "test1": ("w", "s"),
    "test2": ("e", "d"),
    "test3": ("r", "f"),  # ★お好きなキーに変更可
}

QUIT_KEY = "q"
KEY_TIMEOUT = 0.15  # この時間(秒)入力が無ければsignalを0に戻す


class RawTerminal:
    """ターミナルを1文字ずつ即座に読める状態(cbreakモード)にする"""

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old_settings = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *args):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    @staticmethod
    def read_key(timeout=0.0):
        """timeout秒待って入力があれば1文字返す。無ければNone"""
        r, _, _ = select.select([sys.stdin], [], [], timeout)
        if r:
            return sys.stdin.read(1)
        return None


def main():
    servos = {}
    last_pressed = {name: (None, 0.0) for name in key_map}  # {name: (sign, timestamp)}

    try:
        # --- 初期設定 ---
        gpio_setmode()  # gpiozero では no-op (後方互換のために残す)

        # インスタンスを一括生成 (サーボモーター)
        for name, config in servo_configs.items():
            servos[name] = ServoMotor(*config)

        print("[SERVO] キーボード操作を開始します。'q'で終了。")

        with RawTerminal() as term:
            running = True
            while running:
                key = term.read_key(timeout=0.02)

                if key:
                    key = key.lower()
                    if key == QUIT_KEY:
                        running = False

                    for name, (key_plus, key_minus) in key_map.items():
                        if key == key_plus:
                            last_pressed[name] = (1, time.time())
                        elif key == key_minus:
                            last_pressed[name] = (-1, time.time())

                # ========================
                # サーボモーターの操作 (key_mapに従って自動処理)
                # ========================
                now = time.time()
                for name in key_map:
                    sign, ts = last_pressed[name]
                    if sign is not None and (now - ts) < KEY_TIMEOUT:
                        servos[name].signal = sign
                    else:
                        servos[name].signal = 0
                    servos[name].servo_control()

    except KeyboardInterrupt:
        print("\n[SERVO] ユーザーにより中止されました。")

    finally:
        print("[SERVO] リソースを解放しています...")

        # サーボモーターの解放
        for name, s_instance in servos.items():
            try:
                s_instance.cleanup()
                print(f"[{name}] クリーンアップ完了")
            except Exception as e:
                print(f"[{name}] クリーンアップ失敗: {e}")

        print("[SERVO] 安全に終了しました。")


if __name__ == "__main__":
    main()