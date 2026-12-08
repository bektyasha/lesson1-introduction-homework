import torch
import time

def measure_cpu_time(func, *args, **kwargs):
    """Измерение времени выполнения на CPU"""
    start = time.time()
    func(*args, **kwargs)
    end = time.time()
    return (end - start) * 1000  # переводим в миллисекунды

def measure_gpu_time(func, *args, **kwargs):
    """Измерение времени выполнения на GPU с использованием событий CUDA"""
    if not torch.cuda.is_available():
        return None
        
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    torch.cuda.synchronize() # Синхронизация перед стартом
    start_event.record()
    
    func(*args, **kwargs)
    
    end_event.record()
    torch.cuda.synchronize() # Синхронизация после завершения
    
    return start_event.elapsed_time(end_event)

def task_3():
    """3. Сравнение производительности CPU vs CUDA"""
    shapes = [
        (64, 1024, 1024),
        (128, 512, 512),
        (256, 256, 256)
    ]
    
    # Словарь операций (для 3D тензоров matmul работает как batched matrix multiplication)
    operations = {
        "Матричное умножение": lambda t: torch.matmul(t, t.transpose(-1, -2)),
        "Поэлементное сложение": lambda t: t + t,
        "Поэлементное умножение": lambda t: t * t,
        "Транспонирование": lambda t: t.transpose(-1, -2),
        "Сумма всех элементов": lambda t: t.sum()
    }
    
    print(f"{'Операция':<20} | {'Размер':<15} | {'CPU (мс)':<10} | {'GPU (мс)':<10} | {'Ускорение':<10}")
    print("-" * 75)
    
    if not torch.cuda.is_available():
        print("⚠️ ВНИМАНИЕ: CUDA недоступна. Измеряется только время CPU.")
        
    for shape in shapes:
        t_cpu = torch.rand(shape) # Создаем тензор на CPU
        
        for op_name, op_func in operations.items():
            cpu_time = measure_cpu_time(op_func, t_cpu)
            gpu_time = None
            speedup = "N/A"
            
            if torch.cuda.is_available():
                t_gpu = t_cpu.cuda() # Переносим копию на GPU
                gpu_time = measure_gpu_time(op_func, t_gpu)
                
                if gpu_time > 0:
                    speedup = f"{cpu_time / gpu_time:.1f}x"
                else:
                    speedup = "Inf"
                    
            gpu_time_str = f"{gpu_time:.2f}" if gpu_time is not None else "N/A"
            print(f"{op_name:<20} | {str(shape):<15} | {cpu_time:<10.2f} | {gpu_time_str:<10} | {speedup:<10}")

if __name__ == "__main__":
    print("=== Задание 3: Сравнение производительности ===")
    task_3()
    
    print("\n=== 3.4 Анализ результатов (выводы) ===")
    print("1. Наибольшее ускорение на GPU получают операции матричного умножения,")
    print("   так как они идеально распараллеливаются на тысячах ядер CUDA.")
    print("2. Простые операции (сложение, транспонирование) часто ограничены")
    print("   пропускной способностью памяти (memory-bound), поэтому ускорение там меньше.")
    print("3. С ростом размера матриц ускорение от GPU растет, так как накладные расходы")
    print("   на передачу данных (CPU <-> GPU) становятся незначительными.")