import torch

def task_2_1():
    """2.1 Простые вычисления с градиентами"""
    x = torch.tensor(2.0, requires_grad=True)
    y = torch.tensor(3.0, requires_grad=True)
    z = torch.tensor(4.0, requires_grad=True)
    
    # Функция: f(x,y,z) = x^2 + y^2 + z^2 + 2*x*y*z
    f = x**2 + y**2 + z**2 + 2*x*y*z
    f.backward()
    
    # Аналитическая проверка: df/dx = 2x + 2yz
    print(f"Градиент f по x: {x.grad.item():.1f} (аналитически: {2*x.item() + 2*y.item()*z.item():.1f})")
    print(f"Градиент f по y: {y.grad.item():.1f} (аналитически: {2*y.item() + 2*x.item()*z.item():.1f})")
    print(f"Градиент f по z: {z.grad.item():.1f} (аналитически: {2*z.item() + 2*x.item()*y.item():.1f})")

def task_2_2():
    """2.2 Градиент функции потерь (MSE)"""
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    y_true = torch.tensor([2.0, 4.0, 5.0, 4.0])
    
    # Параметры модели с requires_grad=True
    w = torch.tensor(1.5, requires_grad=True)
    b = torch.tensor(0.5, requires_grad=True)
    
    # Прямой проход
    y_pred = w * x + b
    mse = ((y_pred - y_true) ** 2).mean()
    
    # Обратный проход
    mse.backward()
    
    print(f"\nMSE: {mse.item():.4f}")
    print(f"Градиент MSE по w: {w.grad.item():.4f}")
    print(f"Градиент MSE по b: {b.grad.item():.4f}")

def task_2_3():
    """2.3 Цепное правило"""
    x = torch.tensor(1.5, requires_grad=True)
    
    # f(x) = sin(x^2 + 1)
    f = torch.sin(x**2 + 1)
    f.backward()
    
    # Аналитически: df/dx = cos(x^2 + 1) * 2x
    # Используем detach(), чтобы взять численное значение без градиента для проверки
    analytical_grad = torch.cos(x.detach()**2 + 1) * 2 * x.detach()
    
    print(f"\nГрадиент f по x (autograd):   {x.grad.item():.4f}")
    print(f"Градиент f по x (аналитически): {analytical_grad.item():.4f}")

if __name__ == "__main__":
    print("=== Задание 2.1 ===")
    task_2_1()
    
    print("\n=== Задание 2.2 ===")
    task_2_2()
    
    print("\n=== Задание 2.3 ===")
    task_2_3()