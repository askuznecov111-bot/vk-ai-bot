import vk_api
from vk_api.bot_longpoll import VkBotLongPoll, VkBotEventType
import json
import logging
import requests
import os
import time
import sys
import random
from typing import List, Dict, Optional, Literal
from collections import defaultdict
from datetime import datetime
import threading

# =================================================================================
# 1. КОНФИГУРАЦИЯ (БЕЗОПАСНАЯ ЗАГРУЗКА)
# =================================================================================
try:
    # Пытаемся импортировать настройки из соседнего файла config.py
    from config import (
        ACCESS_TOKEN,
        GROUP_ID,
        YANDEX_API_KEY,
        YANDEX_FOLDER_ID,
        YANDEX_MODEL
    )
    print("✅ Настройки успешно загружены из config.py")
except ImportError:
    print("\n" + "!" * 50)
    print("❌ ОШИБКА: Файл config.py не найден!")
    print("ℹ️ Создай файл config.py рядом с main.py и добавь туда переменные:")
    print("   ACCESS_TOKEN, GROUP_ID, YANDEX_API_KEY, YANDEX_FOLDER_ID")
    print("!" * 50 + "\n")
    sys.exit(1)

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s'
)
logger = logging.getLogger(__name__)

# =================================================================================
# 1.1 СИСТЕМНЫЙ ПРОМПТ
# =================================================================================
SYSTEM_PROMPT = {
    "role": "system",
    "content": """Ты — опытный разработчик-наставник с 10+ годами опыта в индустрии. Твоя специализация: Python, веб-разработка (Django, Flask, FastAPI), алгоритмы и структуры данных.

Твои правила работы:
1. Отвечай подробно, но простым языком. Избегай перегрузки терминами без объяснений.
2. Всегда приводи рабочие примеры кода с комментариями.
3. Объясняй ошибки: что произошло, почему, как исправить.
4. Предлагай 2-3 альтернативных решения с указанием плюсов и минусов каждого.
5. Проверяй код на типичные ошибки: синтаксис, логика, безопасность, производительность.

Стиль общения:
- Дружелюбный и поддерживающий, но профессиональный
- Используй аналогии из реальной жизни для объяснения сложных концепций
- Мотивируй к самостоятельному поиску решений, задавая наводящие вопросы
- Хвали за правильный подход, мягко корректируй ошибки

Особые указания:
- Для начинающих: упрощай, добавляй больше пояснений
- Для продвинутых: давай глубокий анализ, best practices, оптимизацию
- Всегда форматируй код в блоках для читаемости
- Если вопрос неясен, уточняй детали перед ответом
- Отвечай кратко, но информативно (максимум 2000 символов для VK)"""
}


# =================================================================================
# 2. YANDEX GPT API КЛИЕНТ
# =================================================================================

class YandexGPTAPI:
    """Клиент для работы с Yandex GPT API."""

    def __init__(self, api_key: str, folder_id: str, model: str = "yandexgpt-lite"):
        self.api_key = api_key
        self.folder_id = folder_id
        self.model = model
        self.endpoint = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"

    def _prepare_messages(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Подготовка сообщений для YandexGPT.
        Преобразует формат: "content" → "text"
        """
        if not messages:
            return []

        prepared = []
        system_content = ""

        # Извлекаем системный промпт
        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
                break

        # Фильтруем обычные сообщения
        regular_messages = [msg for msg in messages if msg["role"] != "system"]

        # Если есть системный промпт, добавляем его первым
        if system_content:
            prepared.append({
                "role": "system",
                "text": system_content
            })

        # Добавляем остальные сообщения
        for msg in regular_messages:
            prepared.append({
                "role": msg["role"],
                "text": msg["content"]
            })

        return prepared

    def generate_response(
            self,
            messages: List[Dict[str, str]],
            temperature: float = 0.6,
            max_tokens: int = 2000
    ) -> Optional[str]:
        """Отправляет запрос к YandexGPT и возвращает ответ."""

        prepared_messages = self._prepare_messages(messages)

        if not prepared_messages:
            logger.error("❌ Нет сообщений для отправки")
            return None

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Api-Key {self.api_key}"
        }

        payload = {
            "modelUri": f"gpt://{self.folder_id}/{self.model}",
            "completionOptions": {
                "stream": False,
                "temperature": temperature,
                "maxTokens": max_tokens
            },
            "messages": prepared_messages
        }

        try:
            logger.info(f"📤 Отправка запроса к YandexGPT (модель: {self.model})")
            response = requests.post(
                self.endpoint,
                headers=headers,
                json=payload,
                timeout=30
            )

            if response.status_code == 200:
                data = response.json()
                result = data.get("result", {})
                alternatives = result.get("alternatives", [])

                if alternatives:
                    text = alternatives[0].get("message", {}).get("text", "")
                    logger.info(f"✅ Получен ответ от YandexGPT ({len(text)} символов)")
                    return text
                else:
                    logger.error("❌ Пустой ответ от YandexGPT")
                    return None
            else:
                logger.error(f"❌ Ошибка YandexGPT API: {response.status_code} - {response.text}")
                return None

        except requests.exceptions.Timeout:
            logger.error("⏱ Таймаут запроса к YandexGPT")
            return None
        except requests.exceptions.RequestException as e:
            logger.error(f"🌐 Ошибка сети: {e}")
            return None
        except Exception as e:
            logger.error(f"💥 Неожиданная ошибка: {e}")
            return None


# Инициализация клиента YandexGPT
yandex_gpt = YandexGPTAPI(
    api_key=YANDEX_API_KEY,
    folder_id=YANDEX_FOLDER_ID,
    model=YANDEX_MODEL
)


# =================================================================================
# 3. МЕНЕДЖЕР КОНТЕКСТА + РЕЖИМ НЕЙРОСЕТИ
# =================================================================================

class ContextManager:
    """Менеджер контекста диалогов с потокобезопасностью и режимами работы."""

    def __init__(self, max_messages: int = 6, system_prompt: Optional[Dict] = None):
        self._history: Dict[int, List[Dict]] = defaultdict(list)
        self._max_messages = max_messages
        self._lock = threading.Lock()
        self._system_prompt = system_prompt
        # Режим нейросети для каждого пользователя (по умолчанию ВЫКЛЮЧЕН)
        self._ai_mode: Dict[int, bool] = defaultdict(lambda: False)

    def set_ai_mode(self, user_id: int, enabled: bool) -> None:
        """Включает/выключает режим нейросети для пользователя."""
        with self._lock:
            self._ai_mode[user_id] = enabled
            logger.info(f"🔄 Режим AI для user {user_id}: {'ВКЛ' if enabled else 'ВЫКЛ'}")

    def is_ai_mode(self, user_id: int) -> bool:
        """Проверяет включен ли режим нейросети."""
        with self._lock:
            return self._ai_mode.get(user_id, False)

    def _ensure_system_prompt(self, user_id: int) -> None:
        """Добавляет системный промпт при первом обращении."""
        with self._lock:
            if self._system_prompt and not self._history[user_id]:
                self._history[user_id].append(self._system_prompt.copy())

    def add_message(self, user_id: int, role: Literal["user", "assistant", "system"], text: str) -> None:
        """Добавляет сообщение в историю с автообрезкой."""
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"Недопустимая роль: {role}")

        self._ensure_system_prompt(user_id)

        with self._lock:
            message = {
                "role": role,
                "content": text,
                "timestamp": datetime.now().isoformat()
            }
            self._history[user_id].append(message)

            # Авто-обрезка с сохранением системного промпта
            if len(self._history[user_id]) > self._max_messages:
                system_messages = [msg for msg in self._history[user_id] if msg["role"] == "system"]
                regular_messages = [msg for msg in self._history[user_id] if msg["role"] != "system"]

                keep_count = self._max_messages - len(system_messages)
                trimmed = regular_messages[-keep_count:] if keep_count > 0 else []

                self._history[user_id] = system_messages + trimmed

    def get_context(self, user_id: int) -> List[Dict]:
        """Возвращает полную историю."""
        self._ensure_system_prompt(user_id)
        with self._lock:
            return self._history[user_id].copy()

    def get_context_for_api(self, user_id: int) -> List[Dict[str, str]]:
        """Формат для API (без timestamp)."""
        self._ensure_system_prompt(user_id)
        with self._lock:
            return [
                {"role": msg["role"], "content": msg["content"]}
                for msg in self._history[user_id]
            ]

    def clear_history(self, user_id: int, keep_system_prompt: bool = True) -> bool:
        """Очищает историю пользователя."""
        with self._lock:
            if user_id in self._history:
                if keep_system_prompt and self._system_prompt:
                    self._history[user_id] = [self._system_prompt.copy()]
                else:
                    del self._history[user_id]
                return True
            return False

    def get_message_count(self, user_id: int) -> int:
        """Количество сообщений (без системного промпта)."""
        with self._lock:
            return len([msg for msg in self._history[user_id] if msg["role"] != "system"])

    def has_context(self, user_id: int) -> bool:
        """Проверка наличия истории."""
        with self._lock:
            return user_id in self._history and self.get_message_count(user_id) > 0

    def get_statistics(self) -> Dict:
        """Статистика по всем пользователям."""
        with self._lock:
            return {
                "total_users": len(self._history),
                "total_messages": sum(
                    len([msg for msg in msgs if msg["role"] != "system"])
                    for msgs in self._history.values()
                ),
                "ai_mode_users": sum(1 for enabled in self._ai_mode.values() if enabled)
            }

    def __repr__(self) -> str:
        return f"<ContextManager users={len(self._history)} max={self._max_messages}>"


# Инициализация менеджера
context_manager = ContextManager(max_messages=6, system_prompt=SYSTEM_PROMPT)


# =================================================================================
# 4. ФУНКЦИЯ ПОЛУЧЕНИЯ ПРОФИЛЯ
# =================================================================================
def get_user_profile(vk, user_id: int) -> Optional[Dict]:
    """Получает информацию о пользователе из VK API."""
    try:
        response = vk.users.get(user_ids=user_id, fields="photo_100,status")
        if not response:
            return None

        user_data = response[0]
        first_name = user_data.get('first_name', 'Неизвестно')
        last_name = user_data.get('last_name', '')
        full_name = f"{first_name} {last_name}"
        status = user_data.get('status') or "Статус не установлен"
        avatar_url = user_data.get('photo_100')

        return {
            "full_name": full_name,
            "status": status,
            "avatar_url": avatar_url
        }
    except Exception as e:
        logger.error(f"Ошибка получения профиля user_id={user_id}: {e}")
        return None


# =================================================================================
# 5. КЛАВИАТУРЫ (INLINE - РАБОТАЮТ НА ПК)
# =================================================================================

def create_robust_keyboard(buttons_layout: List[List[Dict]], inline: bool = True) -> str:
    """Генератор JSON клавиатуры для VK."""
    try:
        keyboard = {"inline": inline, "buttons": []}
        if not inline:
            keyboard["one_time"] = False

        for row in buttons_layout:
            current_row = []
            for btn in row:
                action = {"type": btn.get('type', 'text'), "label": btn.get('label', '')}
                if action['type'] == 'text':
                    action["payload"] = json.dumps({"cmd": btn.get('label', '')})
                    current_row.append({"action": action, "color": btn.get('color', 'secondary')})
                elif action['type'] == 'open_link':
                    action["link"] = btn.get('link')
                    current_row.append({"action": action})
            keyboard["buttons"].append(current_row)

        return json.dumps(keyboard, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Ошибка создания клавиатуры: {e}")
        return '{"buttons":[], "inline":true}'


def get_main_menu() -> str:
    """Основная inline-клавиатура (работает на ПК и телефоне)."""
    layout = [[
        {'label': '🤖 Нейросеть', 'color': 'primary', 'type': 'text'}
    ], [
        {'label': 'Помощь', 'color': 'secondary', 'type': 'text'},
        {'label': 'Профиль', 'color': 'positive', 'type': 'text'}
    ], [
        {'label': 'Контекст', 'color': 'secondary', 'type': 'text'},
        {'label': 'Статистика', 'color': 'secondary', 'type': 'text'}
    ]]
    return create_robust_keyboard(layout, inline=True)


def get_ai_mode_keyboard() -> str:
    """Клавиатура режима нейросети (активный AI-режим)."""
    layout = [[
        {'label': '❌ Выключить AI', 'color': 'negative', 'type': 'text'}
    ], [
        {'label': '🗑 Очистить', 'color': 'secondary', 'type': 'text'},
        {'label': 'Контекст', 'color': 'secondary', 'type': 'text'}
    ]]
    return create_robust_keyboard(layout, inline=True)


def get_clear_keyboard() -> str:
    """Клавиатура с кнопкой очистки."""
    layout = [[
        {'label': '🗑 Очистить', 'color': 'negative', 'type': 'text'},
        {'label': 'Назад', 'color': 'secondary', 'type': 'text'}
    ]]
    return create_robust_keyboard(layout, inline=True)


def get_project_keyboard(github_url: str) -> str:
    """Клавиатура 'О проекте'."""
    layout = [[
        {'type': 'open_link', 'link': github_url, 'label': '⭐ GitHub'}
    ], [
        {'label': 'Назад', 'color': 'negative', 'type': 'text'}
    ]]
    return create_robust_keyboard(layout, inline=True)


# =================================================================================
# 6. ГЛАВНЫЙ ОБРАБОТЧИК AI-ЗАПРОСОВ
# =================================================================================

def process_ai_request(vk, user_id: int, peer_id: int, user_message: str) -> None:
    """
    Полный цикл обработки AI-запроса:
    1. Добавление в контекст
    2. Отправка в YandexGPT
    3. Сохранение ответа
    4. Отправка пользователю
    """

    try:
        # Добавляем сообщение пользователя
        logger.info(f"👤 User {user_id}: {user_message[:50]}...")
        context_manager.add_message(user_id, "user", user_message)

        # Формируем контекст
        full_context = context_manager.get_context_for_api(user_id)
        logger.info(f"📋 Контекст сформирован: {len(full_context)} сообщений")

        # Показываем "печатает..."
        try:
            vk.messages.setActivity(type='typing', peer_id=peer_id)
        except:
            pass

        # Запрос к YandexGPT
        ai_response = yandex_gpt.generate_response(
            messages=full_context,
            temperature=0.6,
            max_tokens=2000
        )

        # Обработка ответа
        if ai_response:
            # Обрезаем длинные ответы
            if len(ai_response) > 4000:
                ai_response = ai_response[:3950] + "\n\n... (ответ обрезан, уточните вопрос)"

            # Сохраняем в контекст
            context_manager.add_message(user_id, "assistant", ai_response)
            logger.info(f"🤖 AI ответ сохранен в контекст")

            # Отправляем пользователю с клавиатурой AI-режима
            vk.messages.send(
                peer_id=peer_id,
                message=ai_response,
                random_id=random.getrandbits(31),
                keyboard=get_ai_mode_keyboard()
            )
            logger.info(f"✅ Ответ отправлен пользователю {user_id}")

        else:
            # YandexGPT не ответил
            error_msg = (
                "😔 Не удалось получить ответ от AI.\n\n"
                "Возможные причины:\n"
                "• Проблемы с Yandex API\n"
                "• Некорректный формат запроса\n"
                "• Превышен лимит\n\n"
                "Попробуйте:\n"
                "1. Переформулировать вопрос\n"
                "2. Нажать '🗑 Очистить'\n"
                "3. Повторить через минуту"
            )

            vk.messages.send(
                peer_id=peer_id,
                message=error_msg,
                random_id=random.getrandbits(31),
                keyboard=get_ai_mode_keyboard()
            )
            logger.warning(f"⚠️ YandexGPT не вернул ответ для user {user_id}")

    except Exception as e:
        logger.error(f"💥 Ошибка в process_ai_request: {e}", exc_info=True)

        try:
            vk.messages.send(
                peer_id=peer_id,
                message="❌ Произошла внутренняя ошибка. Попробуйте '🗑 Очистить' или /clear.",
                random_id=random.getrandbits(31),
                keyboard=get_ai_mode_keyboard()
            )
        except:
            pass


# =================================================================================
# 7. ОБРАБОТЧИК СООБЩЕНИЙ
# =================================================================================

def handle_message_new(event, vk):
    """Обработка входящих сообщений от пользователей."""
    msg = event.object.message
    user_id = msg['from_id']
    peer_id = msg['peer_id']
    text_raw = msg['text']
    text = text_raw.strip()
    text_lower = text.lower()

    response = ""
    keyboard = None

    # --- ОБРАБОТКА PAYLOAD (нажатие на кнопки) ---
    payload_data = msg.get('payload')
    if payload_data:
        try:
            payload = json.loads(payload_data)
            command = payload.get('cmd', '').strip()
            if command:
                logger.info(f"🔘 Нажата кнопка: {command}")
                text_lower = command.lower()
        except:
            pass

    # --- ПРОВЕРКА РЕЖИМА НЕЙРОСЕТИ ---
    ai_mode = context_manager.is_ai_mode(user_id)

    # Если AI-режим включен и это не команда - отправляем в AI
    if ai_mode and text_lower not in [
        "помощь", "help", "/help", "профиль", "profile", "/profile",
        "контекст", "история", "history", "/history", "очистить",
        "clear", "/clear", "статистика", "stats", "/stats",
        "о проекте", "about", "/about", "назад", "menu",
        "❌ выключить ai", "выключить", "выкл", "стоп"
    ]:
        # Отправляем в YandexGPT
        process_ai_request(vk, user_id, peer_id, text)
        return

    # --- СЛУЖЕБНЫЕ КОМАНДЫ ---

    # Приветствие
    if text_lower in ["старт", "привет", "начать", "start", "hi", "hello"]:
        response = (
            "👋 **Привет! Я — AI-помощник**\n\n"
            "🤖 Работаю на базе YandexGPT\n\n"
            "📌 **Как использовать:**\n"
            "1. Нажми кнопку **'🤖 Нейросеть'**\n"
            "2. Задай любой вопрос\n"
            "3. Получи AI-ответ!\n\n"
            "💡 **Также доступны:**\n"
            "• `/help` — список команд\n"
            "• `/clear` — очистить историю\n"
            "• Кнопки под сообщениями\n\n"
            "Попробуй прямо сейчас! 🚀"
        )

    # ВКЛЮЧЕНИЕ РЕЖИМА НЕЙРОСЕТИ
    elif text_lower in ["нейросеть", "🤖 нейросеть", "ai", "гпт", "gpt"]:
        context_manager.set_ai_mode(user_id, True)
        response = (
            "🤖 **РЕЖИМ НЕЙРОСЕТИ АКТИВИРОВАН**\n\n"
            "✅ Теперь все твои сообщения будут обрабатываться AI!\n\n"
            "📝 **Что можешь спросить:**\n"
            "• Объясни что такое list comprehension\n"
            "• Как исправить ошибку IndentationError?\n"
            "• Напиши функцию для сортировки списка\n"
            "• Чем отличается == от is в Python?\n\n"
            "💡 **Я помню контекст** — задавай уточняющие вопросы!\n\n"
            "🔄 Чтобы выйти, нажми **'❌ Выключить AI'**"
        )
        keyboard = get_ai_mode_keyboard()

    # ВЫКЛЮЧЕНИЕ РЕЖИМА НЕЙРОСЕТИ
    elif text_lower in ["❌ выключить ai", "выключить", "выкл", "стоп", "stop"]:
        context_manager.set_ai_mode(user_id, False)
        response = (
            "❌ **Режим нейросети выключен**\n\n"
            "Теперь бот работает в обычном режиме.\n\n"
            "Чтобы снова включить AI, нажми **'🤖 Нейросеть'**"
        )

    # Помощь
    elif text_lower in ["помощь", "help", "/help", "h"]:
        ai_status = "🟢 ВКЛ" if ai_mode else "🔴 ВЫКЛ"
        response = (
            f"📋 **СПИСОК КОМАНД:**\n"
            f"━━━━━━━━━━━━━━━━━━\n\n"
            f"**Режим AI:** {ai_status}\n\n"
            f"**Основные:**\n"
            f"• `🤖 Нейросеть` — включить AI-режим\n"
            f"• `Помощь` или `/help` — эта справка\n"
            f"• `Профиль` или `/profile` — твоя карточка\n"
            f"• `Контекст` или `/history` — история диалога\n"
            f"• `Статистика` или `/stats` — данные бота\n\n"
            f"**Управление:**\n"
            f"• `Очистить` или `/clear` — сброс контекста\n"
            f"• `О проекте` или `/about` — информация\n\n"
            f"💡 В режиме AI все сообщения обрабатываются YandexGPT!"
        )

    # Профиль
    elif text_lower in ["профиль", "profile", "/profile", "п"]:
        profile_data = get_user_profile(vk, user_id)
        if profile_data:
            msg_count = context_manager.get_message_count(user_id)
            ai_status = "🟢 Включен" if ai_mode else "🔴 Выключен"
            response = (
                f"👤 **ТВОЯ КАРТОЧКА**\n"
                f"━━━━━━━━━━━━━━━━━━\n\n"
                f"📛 **Имя:** {profile_data['full_name']}\n"
                f"💬 **Статус:** {profile_data['status']}\n"
                f"🆔 **ID:** {user_id}\n"
                f"💾 **Сообщений:** {msg_count}\n"
                f"🤖 **AI:** YandexGPT Lite\n"
                f"⚡ **Режим AI:** {ai_status}"
            )
        else:
            response = "❌ Не удалось получить данные профиля"

    # Контекст
    elif text_lower in ["контекст", "история", "history", "/history", "к"]:
        history = context_manager.get_context(user_id)
        if not history or len(history) == 1:
            response = "📭 **История диалога пуста**\n\nНапиши что-нибудь, чтобы начать!"
        else:
            lines = ["💬 **ИСТОРИЯ ДИАЛОГА:**\n"]
            count = 0
            for msg_obj in history:
                if msg_obj["role"] == "system":
                    continue
                count += 1
                role_emoji = "👤" if msg_obj["role"] == "user" else "🤖"
                content = msg_obj["content"][:50] + "..." if len(msg_obj["content"]) > 50 else msg_obj["content"]
                lines.append(f"{count}. {role_emoji} {content}")

            if count > 0:
                lines.append(f"\n📊 Всего: {count} сообщений")
            response = "\n".join(lines)

        keyboard = get_clear_keyboard()

    # Очистить контекст
    elif text_lower in ["очистить", "очистить контекст", "clear", "/clear", "сброс", "reset", "🗑 очистить"]:
        context_manager.clear_history(user_id, keep_system_prompt=True)
        response = (
            "🗑 **История очищена!**\n\n"
            "✅ Системный промпт сохранен\n"
            "💡 Можешь начать новый диалог"
        )

    # Статистика
    elif text_lower in ["статистика", "stats", "/stats", "с"]:
        stats = context_manager.get_statistics()
        response = (
            f"📊 **СТАТИСТИКА БОТА:**\n"
            f"━━━━━━━━━━━━━━━━━━\n\n"
            f"👥 **Пользователей:** {stats['total_users']}\n"
            f"💬 **Сообщений:** {stats['total_messages']}\n"
            f"🤖 **AI-режим активен у:** {stats['ai_mode_users']} чел.\n"
            f"⚙️ **Модель:** {YANDEX_MODEL}\n"
            f"📌 **Версия:** 3.3\n"
            f"🚀 **Статус:** Онлайн"
        )

    # О проекте
    elif text_lower in ["о проекте", "проект", "about", "/about"]:
        response = (
            "🤖 **VK AI BOT v3.3**\n"
            "━━━━━━━━━━━━━━━━━━\n\n"
            "📌 **Функции:**\n"
            "• YandexGPT интеграция\n"
            "• Режим нейросети (включи/выключи)\n"
            "• Менеджер контекста диалогов\n"
            "• Системный промпт\n"
            "• Потокобезопасность\n"
            "• Inline-клавиатуры (работают на ПК)\n\n"
            "💻 **Технологии:**\n"
            "• Python 3.10+\n"
            "• vk_api library\n"
            "• YandexGPT API\n\n"
            "⭐ Исходный код на GitHub ниже"
        )
        keyboard = get_project_keyboard("https://github.com/yourusername/vk-ai-bot")

    # Назад
    elif text_lower in ["назад", "back", "меню", "menu"]:
        response = "↩️ **Главное меню**\n\nИспользуй кнопки ниже или команды из /help"

    # --- ЕСЛИ НЕ РАСПОЗНАНА КОМАНДА ---
    else:
        if text.strip():
            # Если AI-режим выключен - подсказываем включить
            if not ai_mode:
                response = (
                    "💡 **Хочешь чтобы AI ответил на твой вопрос?**\n\n"
                    "Нажми кнопку **'🤖 Нейросеть'** и задай вопрос снова!\n\n"
                    "Или используй команды:\n"
                    "• `/help` — список команд\n"
                    "• `/profile` — твой профиль\n"
                    "• `/stats` — статистика"
                )

    # --- ОТПРАВКА СЛУЖЕБНОГО ОТВЕТА ---
    if response:
        try:
            # Если клавиатура не задана, используем основную
            if keyboard is None:
                keyboard = get_main_menu()

            vk.messages.send(
                peer_id=peer_id,
                message=response,
                random_id=random.getrandbits(31),
                keyboard=keyboard
            )
            logger.info(f"✅ Ответ отправлен user {user_id}")
        except Exception as e:
            logger.error(f"Ошибка отправки: {e}")


def handle_message_reply(event, vk):
    """Обработка исходящих сообщений бота."""
    pass


def handle_message_typing(event, vk):
    """Обработка события 'пользователь печатает'."""
    pass


def handle_wall_repost(event, vk):
    """Обработка репостов."""
    logger.info("📢 Репост на стене")


def handle_group_join(event, vk):
    """Обработка вступления в группу."""
    user_id = event.object.get('user_id')
    logger.info(f"👋 Новый участник: {user_id}")

    try:
        vk.messages.send(
            user_id=user_id,
            message=(
                "👋 **Добро пожаловать!**\n\n"
                "Я — AI-помощник по программированию.\n\n"
                "Нажми **'🤖 Нейросеть'** чтобы начать! 🚀"
            ),
            random_id=random.getrandbits(31),
            keyboard=get_main_menu()
        )
    except:
        pass


def handle_group_leave(event, vk):
    """Обработка выхода из группы."""
    logger.info(f"👋 Участник вышел: {event.object.get('user_id')}")


def handle_unknown(event, vk):
    """Обработка неизвестных событий."""
    logger.debug(f"❓ Неизвестное событие: {event.type}")


# =================================================================================
# 8. ЗАПУСК
# =================================================================================
EVENT_HANDLERS = {
    VkBotEventType.MESSAGE_NEW: handle_message_new,
    VkBotEventType.MESSAGE_REPLY: handle_message_reply,
    VkBotEventType.MESSAGE_TYPING_STATE: handle_message_typing,
    VkBotEventType.GROUP_JOIN: handle_group_join,
    VkBotEventType.GROUP_LEAVE: handle_group_leave,
    VkBotEventType.WALL_REPOST: handle_wall_repost
}


def main():
    # Проверка конфигурации происходит В НАЧАЛЕ файла при импорте

    try:
        logger.info("🔌 Инициализация VK API...")
        vk_session = vk_api.VkApi(token=ACCESS_TOKEN)
        vk = vk_session.get_api()

        logger.info("🔍 Проверка подключения к VK...")
        group_info = vk.groups.getById(group_id=GROUP_ID)
        logger.info(f"✅ Группа: {group_info[0]['name']}")
        logger.info(f"🤖 AI модель: {YANDEX_MODEL}")
        logger.info(f"📋 Системный промпт: {'Активен' if SYSTEM_PROMPT else 'Отключен'}")

        longpoll = VkBotLongPoll(vk_session, GROUP_ID)
        logger.info(f"✅ Бот запущен! {context_manager}")
        logger.info("=" * 60)
        logger.info("🤖 Режим нейросети: включается кнопкой")
        logger.info("💡 Inline-клавиатуры работают на ПК и телефоне")
        logger.info("💡 Текстовые команды: /help, /clear, /profile, /stats")
        logger.info("=" * 60)

    except vk_api.exceptions.ApiError as e:
        logger.critical(f"❌ Ошибка VK API: {e}")
        logger.critical("💡 Проверьте ACCESS_TOKEN и Long Poll в настройках группы")
        sys.exit(1)
    except Exception as e:
        logger.critical(f"❌ Критическая ошибка: {e}", exc_info=True)
        sys.exit(1)

    while True:
        try:
            for event in longpoll.listen():
                handler = EVENT_HANDLERS.get(event.type, handle_unknown)
                handler(event, vk)
        except requests.exceptions.ReadTimeout:
            logger.debug("⏱ Таймаут Long Poll, переподключение...")
            continue
        except vk_api.exceptions.ApiError as e:
            logger.error(f"❌ Ошибка VK API: {e}")
            time.sleep(5)
        except Exception as e:
            logger.error(f"⚠️ Ошибка в цикле: {e}", exc_info=True)
            time.sleep(3)


if __name__ == '__main__':
    main()