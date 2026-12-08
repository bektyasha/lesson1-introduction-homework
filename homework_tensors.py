import torch

def task_1_1():
    """1.1 Создание тензоров"""
    t1 = torch.rand(3, 4)                  # Случайные числа от 0 до 1
    t2 = torch.zeros(2, 3, 4)              # Заполнен нулями
    t3 = torch.ones(5, 5)                  # Заполнен единицами
    t4 = torch.arange(16).reshape(4, 4)    # Числа от 0 до 15
    
    return t1, t2, t3, t4

def task_1_2():
    """1.2 Операции с тензорами"""
    A = torch.rand(3, 4)
    B = torch.rand(4, 3)
    
    # Проверка размерностей
    assert A.shape[1] == B.shape[0], "Размерности не подходят для матричного умножения"
    
    A_T = A.T                              # Транспонирование A
    matmul_res = torch.matmul(A, B)        # Матричное умножение (или A @ B)
    elem_mul = A * B.T                     # Поэлементное умножение (B.T имеет размер 3x4, как и A)
    sum_A = A.sum()                        # Сумма всех элементов
    
    return A_T, matmul_res, elem_mul, sum_A

def task_1_3():
    """1.3 Индексация и срезы"""
    T = torch.arange(125).reshape(5, 5, 5)
    
    first_row = T[0, 0, :]                 # Первая строка первой матрицы 5x5
    last_col = T[0, :, -1]                 # Последний столбец первой матрицы 5x5
    center_2x2 = T[2, 1:3, 1:3]            # Подматрица 2x2 из центрального слоя (индекс 2)
    even_indices = T[0::2, 0::2, 0::2]     # Элементы с четными индексами по всем осям
    
    return first_row, last_col, center_2x2, even_indices

def task_1_4():
    """1.4 Работа с формами"""
    T_flat = torch.arange(24)
    shapes = [(2, 12), (3, 8), (4, 6), (2, 3, 4), (2, 2, 2, 3)]
    
    # Преобразуем и сохраняем в список
    reshaped_tensors = [T_flat.reshape(shape) for shape in shapes]
    return reshaped_tensors

if __name__ == "__main__":
    print("=== Задание 1.1 ===")
    t1, t2, t3, t4 = task_1_1()
    print(f"Тензор t4 (4x4):\n{t4}\n")
    
    print("=== Задание 1.2 ===")
    A_T, matmul_res, elem_mul, sum_A = task_1_2()
    print(f"Сумма элементов A: {sum_A.item():.4f}\n")
    
    print("=== Задание 1.3 ===")
    first_row, last_col, center_2x2, even_indices = task_1_3()
    print(f"Центральная 2x2 подматрица:\n{center_2x2}\n")
    
    print("=== Задание 1.4 ===")
    reshaped = task_1_4()
    print(f"Форма последнего тензора: {reshaped[-1].shape} (ожидается (2, 2, 2, 3))")