import vk_api

# --- ВСТАВЬТЕ СЮДА ВАШ ТОКЕН ---
ACCESS_TOKEN = "vk1.a.WGfnA7IAywCTcqx_W4TDGxzH_1IkbaINCn0K930_-T4UYQKlTJZc5e3pA5IMYyAhWng-jFZvaYnKTHKSC7-6P5bu-kpxIQZqaKcquvEF4uYnWBdZs_CFNRW-8TiRwXuNWQvM-rTLnwa1SzmTlwzlt3WgF_2NHyiE-k0M-6FQs1KayDvZ6iO0yjtrT93LuSZ4yLjoNrwOqxqhCWQvs8oRVg"


def check_token():
    print("🕵️♂️ Начинаю проверку токена...")
    try:
        # Подключаемся
        vk_session = vk_api.VkApi(token=ACCESS_TOKEN)
        vk = vk_session.get_api()

        # МАГИЯ: Вызываем метод без параметров.
        # Если токен правильный, он вернет инфо о СВОЕЙ группе.
        group = vk.groups.getById()

        real_group_id = group[0]['id']
        group_name = group[0]['name']

        print("\n" + "=" * 40)
        print("✅ УРА! ТОКЕН РАБОЧИЙ!")
        print(f"🏠 Он принадлежит группе: {group_name}")
        print(f"🔑 ПРАВИЛЬНЫЙ ID ГРУППЫ: {real_group_id}")
        print("=" * 40)
        print("👉 Скопируйте этот ID и вставьте его в main.py")

    except vk_api.exceptions.ApiError as e:
        print("\n" + "=" * 40)
        print("❌ ТОКЕН НЕ РАБОТАЕТ")
        print(f"Ошибка ВК: {e}")

        if e.code == 15:
            print("\nПРИЧИНА: У токена нет прав 'Управление сообществом'.")
            print("РЕШЕНИЕ: Создайте новый токен и поставьте ВСЕ галочки.")
        elif e.code == 5:
            print("\nПРИЧИНА: Токен неверный/истек или скопирован с ошибкой.")
        else:
            print("\nПРИЧИНА: Вы используете токен пользователя, а не сообщества.")
        print("=" * 40)


if __name__ == '__main__':
    check_token()