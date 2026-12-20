import socket
import threading
import struct
import sounddevice as sd
import numpy as np
import time
from fractions import Fraction
from scipy.signal import butter, sosfilt, sosfilt_zi, resample_poly

# 音声設定
RATE = 44100
CHANNELS = 1
CHUNK = 1024

NOISE_GATE_THRESHOLD = 0.03  # 環境に合わせて調整
HIGH_PASS_FREQ = 100

# 使用したいマイクをデバイス名の一部(部分一致・大文字小文字区別なし)で指定する
# 実機で `python3 -c "import sounddevice as sd; print(sd.query_devices())"` を実行してデバイス名を確認

MIC_NAME_HINT = "USB Microphone"

# ================================================================== #
#  通信プロトコル (UDP)
# ================================================================== #

AUDIO_HEADER_FMT = '>cId'
AUDIO_HEADER_SIZE = struct.calcsize(AUDIO_HEADER_FMT)

CLIENT_TIMEOUT_SEC = 3.0
WAIT_LOG_INTERVAL_SEC = 3.0
PING_INTERVAL_SEC = 1.0  # マイクOFF中もこの間隔でクライアントへ生存通知を送る


class AudioStreamServer:
    def __init__(self, port, device_id=None, device_name_hint=MIC_NAME_HINT):
        self.port = port
        self.sock = None
        self.client_addr = None
        self.__last_seen = 0.0
        self.__last_sent = 0.0
        self.__seq = 0

        self.is_streaming = False
        self.stop_event = threading.Event()
        self.control_thread = None
        self.flusher_thread = None
        self.stream = None

        # 送信バッファ
        self.send_buffer = bytearray()
        self.buffer_lock = threading.Lock()
        self.BUFFER_THRESHOLD = CHUNK * 2
        self.device_id = device_id
        self.device_name_hint = device_name_hint

        # マイクが RATE(44100Hz) に対応していない場合は、デバイスのネイティブな
        # サンプルレートで録音し、コールバック内で RATE にリサンプリングする
        self.capture_rate = RATE

        # フィルタ係数を事前計算 (SOS形式 + 状態保持で数値的に安定させる)
        self.sos_hp = butter(4, HIGH_PASS_FREQ / (0.5 * RATE), btype='high', output='sos')
        self.zi_hp = sosfilt_zi(self.sos_hp)

    # ------------------------------------------------------------------
    # 接続待ち (Hello/Ack ハンドシェイク)
    # ------------------------------------------------------------------
    def start_server(self):
        """サーバーを起動してPCからの接続(Hello)を待つ"""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20)
        self.sock.bind(("0.0.0.0", self.port))
        self.sock.settimeout(1.0)

        print(f"Server: ポート {self.port} でPCからの接続要求(Hello)を待機中... (Ctrl+Cで中断できます)")

        wait_start = time.time()
        last_log = wait_start

        try:
            while not self.stop_event.is_set():
                try:
                    data, addr = self.sock.recvfrom(64)
                except socket.timeout:
                    now = time.time()
                    if now - last_log >= WAIT_LOG_INTERVAL_SEC:
                        print(f"[INFO] 接続待機中... ({now - wait_start:.0f}秒経過)")
                        last_log = now
                    continue
                except Exception as e:
                    print(f"サーバーエラー: {e}")
                    return False

                if data[:1] == b'H':
                    self.client_addr = addr
                    self.__last_seen = time.time()
                    self.sock.sendto(b'A', addr)
                    print(f"PCが接続されました: {addr} (待機時間: {time.time() - wait_start:.1f}秒)")
                    return True

        except KeyboardInterrupt:
            print("[INFO] 接続前にユーザーによってキャンセルされました。")
            self.stop_event.set()
            return False

        return False

    # ------------------------------------------------------------------
    # 制御受信ループ (Hello再送/ON-OFFコマンド/Bye)
    # ------------------------------------------------------------------
    def control_listener(self):
        self.sock.settimeout(0.5)
        try:
            while not self.stop_event.is_set():
                try:
                    data, addr = self.sock.recvfrom(64)
                except socket.timeout:
                    self.__check_client_timeout()
                    continue
                except Exception as e:
                    print(f"制御受信エラー：{e}")
                    break

                if not data:
                    continue

                tag = data[:1]

                if tag == b'H':
                    if self.client_addr != addr:
                        print(f"[INFO] PC {addr} が(再)接続しました。")
                    self.client_addr = addr
                    self.__last_seen = time.time()
                    self.sock.sendto(b'A', addr)

                elif tag == b'B' and addr == self.client_addr:
                    print(f"PC {addr} が正常に切断しました。サーバーを終了します。")
                    self.client_addr = None
                    self.is_streaming = False
                    self.stop_event.set()

                elif addr == self.client_addr:
                    # 'P'(キープアライブ) や 'C'(制御コマンド) など、接続済みクライアント
                    # からの受信であれば種別に関わらずタイムアウト判定用の時刻を更新する
                    self.__last_seen = time.time()

                    if tag == b'C' and len(data) >= 2:
                        key = data[1:2]
                        if key == b'0':
                            print("マイク OFF 指示を受信")
                            self.is_streaming = False
                        elif key == b'1':
                            print("マイク ON 指示を受信")
                            self.is_streaming = True
                        # 受信できたことを都度ACKする(冪等なので重複ACKしても問題ない)
                        self.sock.sendto(b'K' + key, addr)
                    # tag == b'P' はキープアライブのみが目的なので追加処理は不要

                self.__check_client_timeout()
        finally:
            self.stop_event.set()

    def __check_client_timeout(self):
        if self.client_addr and (time.time() - self.__last_seen) > CLIENT_TIMEOUT_SEC:
            idle = time.time() - self.__last_seen
            print(f"[WARN] PC {self.client_addr} から{idle:.1f}秒間応答がありません。"
                  f"切断とみなしてサーバーを終了します。")
            self.client_addr = None
            self.is_streaming = False
            self.stop_event.set()

    # ------------------------------------------------------------------
    # 音声処理・送信
    # ------------------------------------------------------------------
    def audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"Audio Status: {status}")

        if not self.is_streaming or not self.client_addr:
            return

        try:
            if indata is None or len(indata) == 0:
                return

            mono = indata[:, 0]

            # デバイスが RATE と異なるサンプルレートで録音している場合は
            # ここで RATE にリサンプリングしてから以降の処理(フィルタ等)を行う
            if self.capture_rate != RATE:
                frac = Fraction(RATE, self.capture_rate).limit_denominator(1000)
                mono = resample_poly(mono, frac.numerator, frac.denominator)
                if len(mono) == 0:
                    return

            filtered, self.zi_hp = sosfilt(self.sos_hp, mono, zi=self.zi_hp)

            rms = np.sqrt(np.mean(filtered ** 2))
            if rms < NOISE_GATE_THRESHOLD:
                audio_int16 = np.zeros_like(filtered, dtype=np.int16)
            else:
                audio_int16 = np.clip(filtered * 32767, -32768, 32767).astype(np.int16)

            with self.buffer_lock:
                self.send_buffer.extend(audio_int16.tobytes())

                if len(self.send_buffer) >= self.BUFFER_THRESHOLD:
                    self.__send_audio(bytes(self.send_buffer))
                    self.send_buffer.clear()

        except Exception as e:
            print(f"音声変換エラー：{e}")

    def __send_audio(self, payload):
        if not self.client_addr:
            return
        self.__seq = (self.__seq + 1) % (1 << 32)
        header = struct.pack(AUDIO_HEADER_FMT, b'S', self.__seq, time.time())
        try:
            self.sock.sendto(header + payload, self.client_addr)
            self.__last_sent = time.time()
        except OSError as e:
            print(f"送信エラー：{e}")
            self.stop_event.set()

    def __send_ping(self):
        if not self.client_addr:
            return
        try:
            self.sock.sendto(b'P', self.client_addr)
            self.__last_sent = time.time()
        except OSError as e:
            print(f"Ping送信エラー：{e}")

    def buffer_flusher(self):
        # マイクONで実データを送っている時はそのまま、OFF中や無音が続く時は
        # 適当なデータを送信し、切断されないようにする
        while not self.stop_event.is_set():
            time.sleep(0.1)

            if self.is_streaming and self.client_addr:
                with self.buffer_lock:
                    if len(self.send_buffer) > 0:
                        self.__send_audio(bytes(self.send_buffer))
                        self.send_buffer.clear()

            if self.client_addr and (time.time() - self.__last_sent) >= PING_INTERVAL_SEC:
                self.__send_ping()

    # ------------------------------------------------------------------
    # サンプルレート解決
    # ------------------------------------------------------------------
    def __resolve_capture_rate(self, device_id, devices):
        """RATE(44100Hz)でこのデバイスを開けるか確認する。
        開けない場合はデバイスのデフォルトサンプルレートにフォールバックする。
        """
        try:
            sd.check_input_settings(
                device=device_id,
                channels=CHANNELS,
                dtype='float32',
                samplerate=RATE,
            )
            return RATE
        except Exception as e:
            print(f"[WARN] {RATE}Hzでの録音に非対応のようです ({e})。"
                  f"デバイスのネイティブなサンプルレートにフォールバックします。")

        native_rate = None
        try:
            if device_id is not None and devices:
                native_rate = int(round(devices[device_id]['default_samplerate']))
            else:
                info = sd.query_devices(device_id, 'input')
                native_rate = int(round(info['default_samplerate']))
        except Exception as e:
            print(f"[WARN] デバイスのネイティブサンプルレート取得に失敗: {e}")

        if not native_rate:
            native_rate = 48000  # 多くのUSBオーディオデバイスのデフォルト値

        try:
            sd.check_input_settings(
                device=device_id,
                channels=CHANNELS,
                dtype='float32',
                samplerate=native_rate,
            )
        except Exception as e:
            print(f"[ERROR] ネイティブレート {native_rate}Hz でも録音を開けません: {e}")
            raise

        print(f"[INFO] 録音サンプルレート: {native_rate}Hz (送信時に{RATE}Hzへリサンプリングします)")
        return native_rate

    # ------------------------------------------------------------------
    # 起動・終了
    # ------------------------------------------------------------------
    def start(self):
        print("\n--- 利用可能なオーディオデバイス ---")
        try:
            devices = sd.query_devices()
            for i, dev in enumerate(devices):
                if dev['max_input_channels'] > 0:
                    print(f"ID {i}: {dev['name']} (入力チャンネル：{dev['max_input_channels']})")
        except Exception as e:
            print(f"デバイス一覧の取得に失敗: {e}")
            devices = []
        print("-----------------------------------\n")

        if not self.start_server():
            if self.sock:
                try:
                    self.sock.close()
                except Exception:
                    pass
            return

        self.control_thread = threading.Thread(target=self.control_listener, daemon=True)
        self.control_thread.start()

        self.flusher_thread = threading.Thread(target=self.buffer_flusher, daemon=True)
        self.flusher_thread.start()

        if self.device_id is None and self.device_name_hint:
            hint = self.device_name_hint.lower()
            for i, dev in enumerate(devices):
                if dev['max_input_channels'] > 0 and hint in dev['name'].lower():
                    self.device_id = i
                    print(f"マイクを名前指定で検出：ID {i} ({dev['name']})")
                    break
            if self.device_id is None:
                print(f"[WARN] 名前に '{self.device_name_hint}' を含む入力デバイスが見つかりませんでした。")

        if self.device_id is None:
            for i, dev in enumerate(devices):
                if 'USB' in dev['name'] and dev['max_input_channels'] > 0:
                    self.device_id = i
                    print(f"USB マイクを自動検出：ID {i} ({dev['name']})")
                    break

        if self.device_id is None:
            print("USBマイクが明示的に見つからないため、デフォルトデバイスを使用します。")
        else:
            print(f"使用するマイク: ID {self.device_id} ({devices[self.device_id]['name']})")

        self.capture_rate = self.__resolve_capture_rate(self.device_id, devices)

        self.stream = sd.InputStream(
            samplerate=self.capture_rate,
            channels=CHANNELS,
            blocksize=CHUNK,
            dtype='float32',
            callback=self.audio_callback,
            device=self.device_id
        )
        self.stream.start()
        print("音声ストリーム準備完了。PC側からの指示（1キー）を待っています...")

        try:
            while not self.stop_event.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("キーボード中断を検出")
        finally:
            self.stop()

    def stop(self):
        print("シャットダウン処理中...")
        self.stop_event.set()

        if self.is_streaming and len(self.send_buffer) > 0:
            with self.buffer_lock:
                self.__send_audio(bytes(self.send_buffer))

        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass

        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass

        print("終了しました")

def main():
    SERVER_PORT = 12345

    # --- 使用するマイクの指定方法 ---
    # デバイスIDが分かっている場合はここに数字を指定
    MIC_DEVICE_ID = None
    
    # python3 -c "import sounddevice as sd; print(sd.query_devices())"

    MIC_NAME_HINT = "USB Microphone"

    streamer = AudioStreamServer(
        SERVER_PORT,
        device_id=MIC_DEVICE_ID,
        device_name_hint=MIC_NAME_HINT,
    )
    streamer.start()

if __name__ == "__main__":
    main()