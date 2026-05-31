import cv2
from deepface import DeepFace
import os

# 1. 設定資料夾路徑 (入力と出力のフォルダパス設定)
input_dir = 'face_data'
output_dir = 'face_data_ok'

# 2. 如果輸出資料夾不存在，則建立它 (出力フォルダがなければ自動作成)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 3. 讀取 face_data 內的每一張圖片 (フォルダ内の画像を1枚ずつ処理)
for filename in os.listdir(input_dir):
    # 確保只處理圖片檔 (画像ファイルのみを対象とする)
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        img_path = os.path.join(input_dir, filename)

        try:
            # 4. 使用 DeepFace 進行臉部情緒辨識
            # enforce_detection=False 避免圖片中找不到臉時程式崩潰
            result = DeepFace.analyze(img_path, actions=['emotion'], enforce_detection=False)

            # 處理 DeepFace 回傳的格式 (串列或字典)
            if isinstance(result, list):
                result = result[0]

            # 取得最可能的情緒 (最も確率の高い感情を取得)
            dominant_emotion = result['dominant_emotion']

            # 5. 使用 OpenCV 讀取圖片，並在上面標註情緒結果
            img = cv2.imread(img_path)

            # 在圖片左上角加上情緒文字 (圖片, 文字, 座標, 字體, 大小, 顏色(BGR), 粗細)
            cv2.putText(img, f"Emotion: {dominant_emotion}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 6. 將結果儲存到 face_data_ok 資料夾
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, img)

            print(f"辨識成功: {filename} -> {dominant_emotion}")

        except Exception as e:
            print(f"辨識失敗 {filename}: {e}")

print(f"\n所有圖片處理完成！請查看 {output_dir} 資料夾。")