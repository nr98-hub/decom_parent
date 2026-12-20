import pygame

def init_controller():
    """
    pygameを初期化して最初のゲームパッドを返す。
    """
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        raise RuntimeError("ゲームパッドが接続されていません")
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    return joystick

def read_controller_state(joystick):
    """
    pygameイベントを処理してゲームパッドの状態をdictで返す。
    軸: -1.0～1.0
    ボタン: 0 or 1
    """
    pygame.event.pump()  # 入力更新

    state = {
        "axes": [joystick.get_axis(i) for i in range(joystick.get_numaxes())],
        "buttons": [joystick.get_button(i) for i in range(joystick.get_numbuttons())],
        "hats": [joystick.get_hat(i) for i in range(joystick.get_numhats())],
    }
    return state

# def normalize_axis(value, deadzone=0.1):
#     """
#     スティックの値を -1.0～1.0 に正規化しつつ、
#     deadzone 以下なら 0 とする。
#     """
#     if abs(value) < deadzone:
#         return 0.0
#     return round(value, 2)

def normalize_axis(values, deadzone=0.1):
    """
    values: スティック軸のリスト（例: [0.1, -0.3, 0.0]）
    deadzone 以下の値は 0 にし、丸めて返す。
    """
    normalized = []

    for v in values:
        if abs(v) < deadzone:
            normalized.append(0.0)
        else:
            normalized.append(round(v, 2))

    return normalized

def print_controller_state(joystick):
    """
    現在のコマンドを見やすく表示（デバッグ用）
    """
    print(read_controller_state(joystick=joystick))
