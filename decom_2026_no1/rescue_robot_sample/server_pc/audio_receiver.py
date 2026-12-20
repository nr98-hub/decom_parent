import socket
import pyaudio
import numpy as np
import time
import sys
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque
from scipy.signal import butter, lfilter
import threading

# オーディオ設定
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100
CHUNK = 1024

# 周波数範囲設定
MIN_FREQ = 200
MAX_FREQ = 3000
FREQ_RESOLUTION = 100

CYCLE_DURATION = 10
MIN_BIT_DURATION = 0.5
STOP_BIT_DURATION = 1.5
threshold = 1000

# ★スレッドセーフなデータ共有
data_lock = threading.Lock()
pattern = deque(maxlen=int(CYCLE_DURATION * RATE / CHUNK))
on_times = []
off_times = []
running = True
current_freq = 0.0  # ★現在の周波数を共有

def print_frequency(data, rate):
    """周波数検出（共有変数更新用）"""
    global current_freq
    data = np.frombuffer(data, dtype=np.int16)
    
    # ★振幅閾値（無音時は 0 を返す）
    if np.max(np.abs(data)) < 100:
        return 0.0
    
    fft = np.fft.fft(data)
    freq = np.fft.fftfreq(len(fft), 1 / rate)
    
    # 正の周波数のみ対象
    positive_mask = freq > 0
    fft_positive = np.abs(fft[positive_mask])
    freq_positive = freq[positive_mask]
    
    index = np.argmax(fft_positive)
    frequency = freq_positive[index]
    
    # ★共有変数を更新（グラフ表示用）
    with data_lock:
        current_freq = frequency
    
    return frequency

def update_plot(frame):
    """グラフ更新"""
    with data_lock:
        ax.clear()
        if len(pattern) > 0:
            time_points = np.linspace(0, CYCLE_DURATION, len(pattern))
            ax.plot(time_points, list(pattern), label='Magnitude', linewidth=0.5)
        for on_time in on_times:
            if 0 <= on_time <= CYCLE_DURATION:
                ax.axvline(x=on_time, color='green', linestyle='--', alpha=0.5)
        for off_time in off_times:
            if 0 <= off_time <= CYCLE_DURATION:
                ax.axvline(x=off_time, color='red', linestyle='--', alpha=0.5)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Magnitude')
        ax.set_title(f'Real-time Sound Pattern (Freq: {current_freq:.1f} Hz)')
        ax.legend(['Magnitude'])
        ax.grid()
        ax.set_ylim(0, 2000)
    return ax,

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y

def moving_average(data, window_size):
    if len(data) < window_size:
        return data
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def display_pattern_in_japanese(on_times, off_times):
    pattern_string = ""
    for i in range(len(on_times)):
        on_time = on_times[i]
        if i < len(off_times):
            off_time = off_times[i]
            pattern_string += f"音声 ON: {on_time:.2f}秒，音声 OFF: {off_time:.2f}秒\n"
        else:
            pattern_string += f"音声 ON: {on_time:.2f}秒\n"
    print(pattern_string)

def control_input(client_conn):
    """制御入力（別スレッド）"""
    global running
    try:
        while running:
            try:
                key = input('コマンド (0:OFF, 1:ON, q:終了): ').strip()
                if key == 'q':
                    running = False
                    break
                if key not in ['0', '1']:
                    print("無効な入力です")
                    continue
                client_conn.sendall(key.encode())
                if key == '0':
                    print("→ マイク OFF 信号送信")
                elif key == '1':
                    print("→ マイク ON 信号送信")
            except EOFError:
                break
    except Exception as e:
        print(f"入力エラー：{e}")
    finally:
        running = False

def receive_audio_tcp(server_port):
    """音声受信・処理"""
    global running, pattern, on_times, off_times, current_freq
    
    # ★PyAudio 初期化（エラーハンドリング追加）
    try:
        audio = pyaudio.PyAudio()
        stream = audio.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            output=True,
            frames_per_buffer=CHUNK
        )
        print("✓ 音声出力デバイス初期化完了")
    except Exception as e:
        print(f"✗ 音声デバイスエラー：{e}")
        print("  デフォルトデバイスを確認してください")
        running = False
        return

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind(("0.0.0.0", server_port))
    server_socket.listen(1)
    server_socket.settimeout(1)

    print(f"Server listening on TCP port {server_port}...")

    client_conn = None
    try:
        while running:
            try:
                client_conn, client_addr = server_socket.accept()
                print(f"Connected by {client_addr}")
                break
            except socket.timeout:
                continue

        if client_conn:
            input_thread = threading.Thread(target=control_input, args=(client_conn,), daemon=True)
            input_thread.start()

            cycle_start_time = time.time()
            last_on_time = cycle_start_time
            on_state = False
            recv_count = 0
            audio_play_count = 0

            while running:
                try:
                    data = client_conn.recv(CHUNK)
                    if not data:
                        print("クライアント切断")
                        break

                    recv_count += 1
                    
                    # ★音声出力（エラーハンドリング）
                    try:
                        stream.write(data)
                        audio_play_count += 1
                    except Exception as e:
                        print(f"音声出力エラー：{e}")
                        break

                    # ★100 回に 1 回ステータス表示
                    if recv_count % 100 == 0:
                        print(f"\n[STATUS] 受信：{recv_count}回，音声出力：{audio_play_count}回，周波数：{current_freq:.1f}Hz")

                    audio_data = np.frombuffer(data, dtype=np.int16)
                    
                    # ★振幅チェック
                    max_amp = np.max(np.abs(audio_data))
                    if max_amp < 100:
                        continue  # 無音はスキップ
                    
                    filtered_data = bandpass_filter(audio_data, MIN_FREQ, MAX_FREQ, RATE)
                    
                    if len(filtered_data) < 10:
                        continue
                        
                    smoothed_data = moving_average(filtered_data, 10)
                    freq = print_frequency(data, RATE)

                    fft_data = np.fft.fft(smoothed_data)
                    freqs = np.fft.fftfreq(len(fft_data), 1 / RATE)

                    magnitude = 0
                    count = 0
                    for f in range(MIN_FREQ, MAX_FREQ, FREQ_RESOLUTION):
                        idx = np.where((freqs >= f) & (freqs < f + FREQ_RESOLUTION))[0]
                        if len(idx) > 0:
                            magnitude += np.abs(fft_data[idx]).mean()
                            count += 1
                    
                    magnitude = magnitude / count if count > 0 else 0

                    current_time = time.time()
                    elapsed_time = current_time - cycle_start_time

                    with data_lock:
                        pattern.append(magnitude)

                        if magnitude > threshold:
                            if not on_state:
                                if current_time - last_on_time >= MIN_BIT_DURATION:
                                    print(f"\n【音声 ON 検出】{elapsed_time:.2f}秒")
                                    on_state = True
                                    on_times.append(elapsed_time)
                        else:
                            if on_state:
                                if current_time - last_on_time >= MIN_BIT_DURATION:
                                    print(f"\n【音声 OFF 検出】{elapsed_time:.2f}秒")
                                    on_state = False
                                    off_times.append(elapsed_time)
                                    last_on_time = current_time

                        if elapsed_time >= CYCLE_DURATION:
                            if elapsed_time - last_on_time >= STOP_BIT_DURATION:
                                print("\nサイクル完了")
                                display_pattern_in_japanese(on_times, off_times)
                            cycle_start_time = current_time
                            on_times.clear()
                            off_times.clear()
                            pattern.clear()

                except socket.timeout:
                    continue
                except Exception as e:
                    print(f"エラー：{e}")
                    break

    except KeyboardInterrupt:
        print("\nサーバー停止")
    finally:
        running = False
        print("シャットダウン処理中...")
        
        # ★Jetson 側に終了を通知（Broken pipe 防止）
        if client_conn:
            try:
                client_conn.close()
                print("✓ クライアントソケット閉じました")
            except:
                pass
        
        if stream:
            stream.stop_stream()
            stream.close()
            print("✓ 音声ストリーム停止")
        
        if audio:
            audio.terminate()
            print("✓ PyAudio 終了")
        
        if server_socket:
            server_socket.close()
            print("✓ サーバーソケット閉じました")

if __name__ == "__main__":
    server_port = 12345
    
    audio_thread = threading.Thread(target=receive_audio_tcp, args=(server_port,), daemon=False)
    audio_thread.start()

    fig, ax = plt.subplots(figsize=(10, 5))
    ani = FuncAnimation(fig, update_plot, interval=100, blit=False, cache_frame_data=False)
    
    print("波形表示ウィンドウを表示中... 'q' で終了")
    
    try:
        plt.show()
    finally:
        running = False
        audio_thread.join(timeout=2)
        print("プログラム終了")