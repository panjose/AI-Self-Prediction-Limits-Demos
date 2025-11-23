import time
import inspect

def halt_predictor(program, input_data):
    """
    一个假设的完美判定器。
    在现实中，这样的通用函数是不存在的（图灵已证明）。
    这里我们模拟它总是返回 True（即预测程序会停止），
    以此来触发悖论。
    """
    print(">> [判定器] 正在分析程序...")
    # 模拟判定器总是认为程序会停
    return True 

def paradoxical_program(predictor_source_code):
    """
    这个就是前文提到的病态程序 D。
    它接收自己的源码（或判定器的源码）作为输入。
    """
    print(f"-> [程序D] 被启动。我正在询问判定器，如果我运行我自己，会不会停？")
    
    # 询问判定器：
    prediction = halt_predictor(predictor_source_code, predictor_source_code)
    
    if prediction:
        print(f"-> [程序D] 判定器说我会【停】。")
        print(f"-> [程序D] 为了证明它错了，我决定进入【死循环】！")
        
        # --- 为了演示安全，我们只循环5次，模拟无限循环 ---
        counter = 0
        while True:
            print(f"   [死循环中...] 悖论正在发生 {counter+1}")
            time.sleep(0.5)
            counter += 1
            if counter >= 5:
                print("   [系统提示] 为了防止程序卡死，强制跳出循环。但在理论上，这里会永远运行下去。")
                break
    else:
        print(f"-> [程序D] 判定器说我会【死循环】。")
        print(f"-> [程序D] 为了证明它错了，我现在立刻【停止】！")
        return

if __name__ == "__main__":
    print("=== 停机问题悖论演示 ===")
    # 将函数本身作为源码传入（模拟自指）
    source_code = inspect.getsource(halt_predictor)
    paradoxical_program(source_code)