import cv2
import torch
import base64

class YOLOInference:
    def __init__(self, model_path="best.pt", conf_thresh=0.25):
        """
        Jetson Nano 向け YOLOv5 モデルのロード
        """
        # CUDAが使えるか確認してデバイスを指定
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # PyTorch Hub 経由で YOLOv5 をロード (yolov5 リポジトリのカスタム重みを読み込み)
        self.model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path, force_reload=False)
        self.model.to(self.device).eval()
        self.model.conf = conf_thresh  # 検出の閾値設定
        
        print(f"[YoloInference] Loaded YOLOv5 model {model_path} on {self.device}")

    def run_inference(self, frame):
        """
        フレームを推論して結果をdictリストで返す
        """
        # 推論の実行（内部でBGR->RGB変換やリサイズが自動で行われます）
        with torch.no_grad():
            results = self.model(frame)

        # 検出結果の取得 (pandas DataFrame 形式で抽出すると高速です)
        # xmin, ymin, xmax, ymax, confidence, class, name
        detections = results.pandas().xyxy[0]
        
        output = []
        for _, row in detections.iterrows():
            output.append({
                "x1": float(row['xmin']),
                "y1": float(row['ymin']),
                "x2": float(row['xmax']),
                "y2": float(row['ymax']),
                "conf": float(row['confidence']),
                "class": int(row['class']),
                "name": str(row['name'])
            })

        return output

    def encodeframe(self, frame):
        """
        フレームをJPEG圧縮してbase64文字列に変換
        """
        # cv2.imencode は (success, buffer) のタプルを返すため [1] を指定
        success, buffer = cv2.imencode('.jpg', frame)
        if not success:
            return ""
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')
        return jpg_as_text