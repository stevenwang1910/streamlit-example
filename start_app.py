import subprocess
import time
import sys

def start_streamlit_app():
    # 启动Streamlit应用
    process = subprocess.Popen(
        ['streamlit', 'run', 'streamlit_app.py', '--server.headless=true', '--server.port=8501'],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    # 等待应用启动
    time.sleep(3)
    
    # 检查应用是否成功启动
    try:
        # 读取输出
        stdout, stderr = process.communicate(timeout=10)
        print("应用启动成功！")
        print("输出:", stdout)
        print("错误:", stderr)
    except subprocess.TimeoutExpired:
        print("应用正在运行中...")
        
    return process

if __name__ == '__main__':
    start_streamlit_app()