import onnxruntime
import numpy as np

def main():
    # ONNXモデルへのパス
    model_path = "onnx/dinov2_vits14.onnx"

    # 推論セッションの作成
    try:
        session = onnxruntime.InferenceSession(model_path)
    except Exception as e:
        print(f"Error loading the ONNX model: {e}")
        print("Please ensure the model file exists at the specified path and is a valid ONNX model.")
        return

    # 入力情報の取得
    input_name = session.get_inputs()[0].name
    # DINOv2の標準的な入力サイズの一つである 224x224 に固定
    # (バッチサイズ, チャンネル数, 高さ, 幅)
    input_shape = (1, 3, 224, 224)

    # 固定長のダミー入力データを作成 (正規化されていることを想定)
    dummy_input = np.random.rand(*input_shape).astype(np.float32)

    print(f"Running inference on model: {model_path}")
    print(f"Input shape: {dummy_input.shape}")

    # 推論の実行
    try:
        result = session.run(None, {input_name: dummy_input})
    except Exception as e:
        print(f"An error occurred during inference: {e}")
        return

    # 出力結果の表示
    output = result[0]
    print(f"Inference successful.")
    print(f"Output shape: {output.shape}")
    print("Output (first 5 values):", output.flatten()[:5])

if __name__ == "__main__":
    # 必要なライブラリがインストールされているか確認
    try:
        import onnxruntime
        import numpy
    except ImportError as e:
        print(f"Missing required library: {e.name}")
        print("Please install it by running: pip install onnxruntime numpy")
    else:
        main()
