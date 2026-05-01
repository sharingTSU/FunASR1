#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
验证脚本：测试 FunASR 热词参数传递功能
=========================================

功能说明：
1. 测试 model.generate() 接口的热词传递
2. 捕获网络请求（如果使用 Gradio）
3. 验证热词参数的传递格式和效果

注意事项：
- 原项目中未找到明确命名为 gradio_demo.py 的文件
- FunASR 主要使用 model.generate() 接口，而非 model.transcribe()
- 支持热词的模型：contextual_paraformer, seaco_paraformer
"""

import argparse
import json
import logging
import os
import tempfile
import time
from typing import Optional, List

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_hotword_basic():
    """
    测试基本的热词传递功能
    使用 seaco_paraformer 模型测试热词参数
    """
    logger.info("=" * 60)
    logger.info("测试 1: 基本热词传递功能测试")
    logger.info("=" * 60)
    
    try:
        from funasr import AutoModel
        
        # 加载支持热词的模型
        logger.info("正在加载 seaco_paraformer 模型...")
        model = AutoModel(
            model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            device="cuda:0" if __import__('torch').cuda.is_available() else "cpu",
        )
        
        # 测试音频文件
        test_audio = "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav"
        
        # 测试 1: 不使用热词
        logger.info("\n测试 1.1: 不使用热词的识别结果")
        res_without_hotword = model.generate(
            input=test_audio,
        )
        logger.info(f"识别结果: {json.dumps(res_without_hotword, ensure_ascii=False, indent=2)}")
        
        # 测试 2: 使用空格分隔的热词字符串
        logger.info("\n测试 1.2: 使用空格分隔的热词字符串")
        hotwords_str = "达摩院 魔搭"
        logger.info(f"热词参数: hotword='{hotwords_str}'")
        res_with_hotword = model.generate(
            input=test_audio,
            hotword=hotwords_str,
        )
        logger.info(f"识别结果: {json.dumps(res_with_hotword, ensure_ascii=False, indent=2)}")
        
        # 测试 3: 使用热词文件
        logger.info("\n测试 1.3: 使用热词文件")
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write("达摩院\n")
            f.write("魔搭\n")
            hotword_file = f.name
        
        logger.info(f"热词文件: {hotword_file}")
        logger.info(f"热词文件内容: {open(hotword_file, 'r', encoding='utf-8').read()}")
        
        res_with_hotword_file = model.generate(
            input=test_audio,
            hotword=hotword_file,
        )
        logger.info(f"识别结果: {json.dumps(res_with_hotword_file, ensure_ascii=False, indent=2)}")
        
        # 清理临时文件
        os.unlink(hotword_file)
        
        logger.info("\n" + "=" * 60)
        logger.info("基本热词测试完成！")
        logger.info("=" * 60)
        
        return {
            "without_hotword": res_without_hotword,
            "with_hotword_str": res_with_hotword,
            "with_hotword_file": res_with_hotword_file,
        }
        
    except Exception as e:
        logger.error(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_hotword_with_gradio():
    """
    创建一个简单的 Gradio demo 来测试热词功能
    并捕获网络请求
    """
    logger.info("\n" + "=" * 60)
    logger.info("测试 2: Gradio Demo 热词功能测试")
    logger.info("=" * 60)
    
    try:
        import gradio as gr
        from funasr import AutoModel
        
        # 加载模型
        logger.info("正在加载模型...")
        model = AutoModel(
            model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            device="cuda:0" if __import__('torch').cuda.is_available() else "cpu",
        )
        
        def transcribe_audio(audio, hotwords):
            """
            音频转写函数
            参数:
                audio: 音频文件路径或 numpy 数组
                hotwords: 热词字符串，空格分隔
            """
            logger.info(f"收到请求: audio={audio}, hotwords={hotwords}")
            
            start_time = time.time()
            
            # 准备热词参数
            hotword_param = hotwords.strip() if hotwords.strip() else None
            
            # 调用模型
            result = model.generate(
                input=audio,
                hotword=hotword_param,
            )
            
            end_time = time.time()
            latency = end_time - start_time
            
            logger.info(f"识别结果: {result}")
            logger.info(f"延迟: {latency:.3f}秒")
            
            # 格式化输出
            output_text = result[0]['text'] if result else "识别失败"
            
            # 返回结果和详细信息
            return (
                output_text,
                json.dumps(result, ensure_ascii=False, indent=2),
                f"延迟: {latency:.3f}秒",
                f"热词参数: {hotword_param}"
            )
        
        # 创建 Gradio 界面
        with gr.Blocks(title="FunASR 热词测试 Demo") as demo:
            gr.Markdown("# FunASR 热词功能测试 Demo")
            gr.Markdown("## 测试热词参数对识别结果的影响")
            
            with gr.Row():
                with gr.Column():
                    audio_input = gr.Audio(
                        label="输入音频",
                        type="filepath"
                    )
                    hotwords_input = gr.Textbox(
                        label="热词（空格分隔）",
                        placeholder="例如：达摩院 魔搭",
                        value="达摩院 魔搭"
                    )
                    submit_btn = gr.Button("开始识别")
                
                with gr.Column():
                    text_output = gr.Textbox(
                        label="识别结果",
                        lines=5
                    )
                    json_output = gr.Textbox(
                        label="详细结果 (JSON)",
                        lines=10
                    )
                    latency_output = gr.Textbox(
                        label="性能信息",
                        lines=2
                    )
                    hotword_info_output = gr.Textbox(
                        label="热词参数信息",
                        lines=2
                    )
            
            # 绑定事件
            submit_btn.click(
                fn=transcribe_audio,
                inputs=[audio_input, hotwords_input],
                outputs=[text_output, json_output, latency_output, hotword_info_output]
            )
            
            # 添加示例
            gr.Markdown("## 测试示例")
            gr.Examples(
                examples=[
                    ["https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav", "达摩院 魔搭"],
                    ["https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav", ""],
                ],
                inputs=[audio_input, hotwords_input],
            )
            
            gr.Markdown("""
            ## 使用说明
            1. 上传音频文件或使用示例音频
            2. 在热词输入框中输入热词，多个热词用空格分隔
            3. 点击"开始识别"按钮
            4. 查看识别结果和热词参数的影响
            
            ## 热词格式说明
            - **空格分隔的字符串**: 例如 "达摩院 魔搭"
            - **本地文件路径**: 例如 "/path/to/hotwords.txt"（文件中每行一个热词）
            - **URL 地址**: 例如 "https://example.com/hotwords.txt"
            
            ## 网络请求捕获说明
            要捕获 Gradio 的网络请求，可以：
            1. 使用浏览器开发者工具（F12）查看 Network 标签
            2. 或者使用 mitmproxy 等工具进行抓包
            3. Gradio 使用 WebSocket 通信，请求格式为 JSON
            """)
        
        # 启动 Gradio 服务
        logger.info("正在启动 Gradio 服务...")
        logger.info("服务地址: http://localhost:7860")
        logger.info("按 Ctrl+C 停止服务")
        
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            debug=True
        )
        
    except ImportError as e:
        logger.error(f"缺少依赖: {e}")
        logger.info("请安装 gradio: pip install gradio")
    except Exception as e:
        logger.error(f"Gradio 测试失败: {e}")
        import traceback
        traceback.print_exc()


def test_network_request_capture():
    """
    模拟捕获 Gradio 网络请求
    展示请求的 JSON 格式
    """
    logger.info("\n" + "=" * 60)
    logger.info("测试 3: 网络请求格式分析")
    logger.info("=" * 60)
    
    # 模拟 Gradio 的请求格式
    example_request = {
        "fn_index": 0,
        "data": [
            "/path/to/audio.wav",  # 音频文件路径
            "达摩院 魔搭"  # 热词参数
        ],
        "session_hash": "abc123",
        "event_data": None,
        "trigger_id": 1,
    }
    
    logger.info("Gradio WebSocket 请求格式示例:")
    logger.info(json.dumps(example_request, ensure_ascii=False, indent=2))
    
    # 模拟热词参数的传递路径
    logger.info("\n热词参数传递路径:")
    logger.info("1. 用户在 Gradio UI 输入框中输入热词: '达摩院 魔搭'")
    logger.info("2. Gradio 前端通过 WebSocket 发送请求到后端")
    logger.info("3. 后端接收参数: hotwords='达摩院 魔搭'")
    logger.info("4. 调用 model.generate(input=audio, hotword='达摩院 魔搭')")
    logger.info("5. 在 model.inference() 中调用 generate_hotwords_list() 处理热词")
    logger.info("6. 热词被转换为 token ID 列表，供解码器使用")
    
    # 模拟 generate_hotwords_list 的处理过程
    logger.info("\ngenerate_hotwords_list 处理过程:")
    logger.info("输入: '达摩院 魔搭'")
    logger.info("处理步骤:")
    logger.info("  1. 检查是否为 None: 否")
    logger.info("  2. 检查是否为本地 .txt 文件: 否")
    logger.info("  3. 检查是否为 URL: 否")
    logger.info("  4. 按空格分割为热词列表: ['达摩院', '魔搭']")
    logger.info("  5. 使用 tokenizer 将热词转换为 token ID")
    logger.info("  6. 添加特殊 token <s> 作为结束标记")
    logger.info("输出: [[token_ids_for_达摩院], [token_ids_for_魔搭], [sos_token_id]]")


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(
        description="FunASR 热词参数验证脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        使用示例:
        python test_hotword.py --test basic          # 运行基本热词测试
        python test_hotword.py --test gradio         # 启动 Gradio Demo
        python test_hotword.py --test network        # 显示网络请求格式
        python test_hotword.py --test all            # 运行所有测试
        """
    )
    
    parser.add_argument(
        "--test",
        type=str,
        default="basic",
        choices=["basic", "gradio", "network", "all"],
        help="要运行的测试类型"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("FunASR 热词参数验证脚本")
    logger.info("=" * 60)
    logger.info(f"测试类型: {args.test}")
    logger.info(f"当前时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    if args.test == "basic" or args.test == "all":
        test_hotword_basic()
    
    if args.test == "gradio" or args.test == "all":
        test_hotword_with_gradio()
    
    if args.test == "network" or args.test == "all":
        test_network_request_capture()
    
    logger.info("\n" + "=" * 60)
    logger.info("测试完成！")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
