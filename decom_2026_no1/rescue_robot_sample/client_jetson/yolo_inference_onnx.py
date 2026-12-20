import onnxruntime
import cv2
import numpy as np
import base64

class YOLOInferenceONNX:
    def __init__(self, model_path="best_2.onnx", conf_thres=0.25, iou_thres=0.45):
        """
        ONNX モデルをロード
        Python 3.6 対応のため、f-string はシンプルに、型ヒントは避ける
        """
        # セッションの作成 (CPU 実行プロバイダー)
        # Python 3.6 + 古い onnxruntime では GPU 設定が難しいため CPU を基本とします
        self.session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        
        # 入力/output の名前と形状を取得
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        # 入力サイズ (例：[1, 3, 640, 640]) から 640 を取得
        self.img_size = self.input_shape[2] 
        
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        
        print("[YOLOInferenceONNX] Loaded model {}".format(model_path))

    def preprocess(self, frame):
        """
        画像の前処理 (Letterbox, 正規化，CHW 変換)
        """
        # 1. Letterbox リサイズ (アスペクト比を維持して 640x640 に)
        h0, w0 = frame.shape[:2]
        scale = min(self.img_size / h0, self.img_size / w0)
        new_h, new_w = int(h0 * scale), int(w0 * scale)
        
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # パディング (灰色で埋める)
        delta_h = self.img_size - new_h
        delta_w = self.img_size - new_w
        top, bottom = delta_h // 2, delta_h - (delta_h // 2)
        left, right = delta_w // 2, delta_w - (delta_w // 2)
        
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        
        # 2. BGR -> RGB 変換
        padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        
        # 3. 正規化 (0-255 -> 0.0-1.0)
        padded = padded.astype(np.float32) / 255.0
        
        # 4. HWC -> CHW 変換 (Batch, Channel, Height, Width)
        input_tensor = np.transpose(padded, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, axis=0)
        
        return input_tensor, (scale, (left, top))

    def postprocess(self, output, frame_shape, preprocess_params):
        """
        出力の後処理 (デコード，NMS，座標補正)
        YOLOv8 の ONNX 出力は通常 (1, 84, 8400) [x, y, w, h, cls...]
        """
        predictions = np.squeeze(output).T  # (8400, 84)
        
        #  scores と boxes に分割
        # YOLOv8: 0-3 が box(cx, cy, w, h), 4-83 が class scores
        boxes = predictions[:, :4]
        scores = predictions[:, 4:]
        
        # クラスごとの最大スコアとインデックス
        classes_scores = np.max(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)
        
        # 信頼度フィルタ
        mask = classes_scores > self.conf_thres
        filtered_boxes = boxes[mask]
        filtered_scores = classes_scores[mask]
        filtered_class_ids = class_ids[mask]
        
        if len(filtered_boxes) == 0:
            return []
        
        # 座標変換 (cx, cy, w, h) -> (x1, y1, x2, y2)
        # かつ、前処理でのスケーリングを元に戻す
        scale, (pad_left, pad_top) = preprocess_params
        h0, w0 = frame_shape[:2]
        
        # cx, cy, w, h を x1, y1, x2, y2 に
        x1 = filtered_boxes[:, 0] - filtered_boxes[:, 2] / 2
        y1 = filtered_boxes[:, 1] - filtered_boxes[:, 3] / 2
        x2 = filtered_boxes[:, 0] + filtered_boxes[:, 2] / 2
        y2 = filtered_boxes[:, 1] + filtered_boxes[:, 3] / 2
        
        # パディングを引いて、スケールで割って元画像サイズに戻す
        x1 = (x1 - pad_left) / scale
        y1 = (y1 - pad_top) / scale
        x2 = (x2 - pad_left) / scale
        y2 = (y2 - pad_top) / scale
        
        # 画像外に出ないようクリップ
        x1 = np.clip(x1, 0, w0)
        y1 = np.clip(y1, 0, h0)
        x2 = np.clip(x2, 0, w0)
        y2 = np.clip(y2, 0, h0)
        
        # NMS (Non-Maximum Suppression)
        # cv2.dnn.NMSBoxes は古い OpenCV でも利用可能
        boxes_list = np.concatenate([x1.reshape(-1, 1), y1.reshape(-1, 1), 
                                     x2.reshape(-1, 1), y2.reshape(-1, 1)], axis=1)
        
        indices = cv2.dnn.NMSBoxes(boxes_list.tolist(), filtered_scores.tolist(), 
                                   self.conf_thres, self.iou_thres)
        
        results = []
        if len(indices) > 0:
            # indices の形状が環境によって異なる場合があるためフラット化
            indices = indices.flatten() 
            for i in indices:
                idx = int(i)
                results.append({
                    "x1": float(x1[idx]),
                    "y1": float(y1[idx]),
                    "x2": float(x2[idx]),
                    "y2": float(y2[idx]),
                    "class": int(filtered_class_ids[idx]),
                    "conf": float(filtered_scores[idx])
                })
                
        return results

    def run_inference(self, frame):
        """
        フレームを推論して結果を dict で返す
        """
        # 1. 前処理
        input_tensor, params = self.preprocess(frame)
        
        # 2. 推論
        outputs = self.session.run(None, {self.input_name: input_tensor})
        
        # 3. 後処理
        results = self.postprocess(outputs[0], frame.shape, params)
        
        return results

    def encodeframe(self, frame):
        """
        フレームを JPEG 圧縮して base64 文字列に変換
        元のコードのバグ (imencode の戻り値) を修正
        """
        retval, buffer = cv2.imencode('.jpg', frame)
        if not retval:
            return ""
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')
        return jpg_as_text

# # 使用例
# if __name__ == "__main__":
#     # model_path は .onnx ファイルを指定してください
#     detector = YOLOInferenceONNX(model_path="best_2.onnx")
    
#     # テスト用画像読み込み
#     img = cv2.imread("test.jpg")
#     if img is not None:
#         results = detector.run_inference(img)
#         print("Detected objects:", len(results))
#         for r in results:
#             print(r)
            
#         # エンコードテスト
#         b64 = detector.encodeframe(img)
#         print("Encoded length:", len(b64))