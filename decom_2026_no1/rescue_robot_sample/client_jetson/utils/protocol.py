import json

def make_message(data: dict):
    """JSON形式のメッセージを生成"""
    return json.dumps(data).encode("utf-8") + b"\n"

def parse_message(raw_bytes):
    """受信したJSONメッセージをdictに変換"""
    return json.loads(raw_bytes.decode("utf-8"))    
