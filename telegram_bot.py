#!/usr/bin/env python3
"""
Телеграм бот для юридических консультаций с использованием LLM и векторной базы Qdrant
"""

import os
import logging
import asyncio
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application, CommandHandler, MessageHandler, CallbackQueryHandler,
    ContextTypes, filters
)

from services.vector_search import VectorSearchService
from services.llm_service import LLMService
from services.config import Config
from handlers.keyboard_handlers import KeyboardHandlers
from handlers.message_handlers import MessageHandlers

# Загружаем переменные окружения
load_dotenv()

# Настройка логирования
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)


class LegalChatBot:
    """Основной класс телеграм бота для юридических консультаций"""
    
    def __init__(self):
        self.config = Config()
        self.vector_search = VectorSearchService()
        self.llm_service = LLMService()
        self.keyboard_handlers = KeyboardHandlers()
        self.message_handlers = MessageHandlers(
            vector_search=self.vector_search,
            llm_service=self.llm_service
        )
        
        # Инициализируем бота
        self.application = Application.builder().token(self.config.TELEGRAM_BOT_TOKEN).build()
        self._setup_handlers()
    
    def _setup_handlers(self):
        """Настройка обработчиков команд и сообщений"""
        
        # Команды
        self.application.add_handler(CommandHandler("start", self.start_command))
        self.application.add_handler(CommandHandler("help", self.help_command))
        self.application.add_handler(CommandHandler("search", self.search_command))
        self.application.add_handler(CommandHandler("settings", self.settings_command))
        
        # Обработчики inline-кнопок
        self.application.add_handler(CallbackQueryHandler(self.keyboard_handlers.handle_callback_query))
        
        # Обработчики сообщений
        self.application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.message_handlers.handle_text_message))
        self.application.add_handler(MessageHandler(filters.Document.ALL, self.message_handlers.handle_document))
    
    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /start"""
        user = update.effective_user
        welcome_text = f"""
🤖 <b>Добро пожаловать в Юридический Чат-Бот!</b>

Привет, {user.first_name}! Я помогу вам с юридическими вопросами, используя базу знаний российского права.

<b>Что я умею:</b>
• 📚 Отвечать на вопросы по гражданскому праву
• 🔍 Искать информацию в правовых документах
• 💡 Давать разъяснения по статьям ГК РФ
• 📋 Анализировать договоры и сделки

<b>Как пользоваться:</b>
• Просто напишите ваш вопрос
• Используйте кнопки для быстрого доступа к функциям
• Загружайте документы для анализа

Начните с вопроса или выберите действие ниже:
        """
        
        keyboard = [
            [InlineKeyboardButton("🔍 Задать вопрос", callback_data="ask_question")],
            [InlineKeyboardButton("📚 Поиск по базе", callback_data="search_database")],
            [InlineKeyboardButton("⚙️ Настройки", callback_data="settings")],
            [InlineKeyboardButton("❓ Помощь", callback_data="help")]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await update.message.reply_text(
            welcome_text,
            parse_mode='HTML',
            reply_markup=reply_markup
        )
    
    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /help"""
        help_text = """
<b>📖 Справка по использованию бота</b>

<b>Основные команды:</b>
/start - Запуск бота и главное меню
/help - Эта справка
/search - Поиск по базе знаний
/settings - Настройки бота

<b>Как задать вопрос:</b>
1. Просто напишите ваш вопрос в чат
2. Бот найдет релевантную информацию в базе знаний
3. Сформирует ответ на основе найденных данных

<b>Примеры вопросов:</b>
• "Что такое договор купли-продажи?"
• "Сроки исковой давности по гражданским делам"
• "Права и обязанности сторон по договору"
• "Недействительность сделок"

<b>Дополнительные функции:</b>
• Загрузка документов для анализа
• Поиск по конкретным статьям ГК РФ
• Получение разъяснений по правовым нормам

Если у вас есть вопросы, просто напишите мне!
        """
        
        keyboard = [
            [InlineKeyboardButton("🔙 Назад в меню", callback_data="main_menu")]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await update.message.reply_text(
            help_text,
            parse_mode='HTML',
            reply_markup=reply_markup
        )
    
    async def search_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /search"""
        search_text = """
🔍 <b>Поиск по базе знаний</b>

Введите ваш поисковый запрос, и я найду релевантную информацию в базе правовых документов.

<b>Советы для эффективного поиска:</b>
• Используйте ключевые слова
• Указывайте конкретные статьи или разделы
• Формулируйте запросы четко и конкретно

<b>Примеры запросов:</b>
• "статья 153 ГК РФ"
• "договор аренды"
• "ответственность за нарушение договора"
• "сроки исполнения обязательств"
        """
        
        keyboard = [
            [InlineKeyboardButton("🔙 Назад в меню", callback_data="main_menu")]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await update.message.reply_text(
            search_text,
            parse_mode='HTML',
            reply_markup=reply_markup
        )
    
    async def settings_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Обработчик команды /settings"""
        settings_text = """
⚙️ <b>Настройки бота</b>

<b>Текущие настройки:</b>
• Модель LLM: GigaChat-2-Max
• Векторная база: Qdrant Cloud
• Язык ответов: Русский
• Максимум результатов поиска: 5

<b>Доступные настройки:</b>
        """
        
        keyboard = [
            [InlineKeyboardButton("🔧 Изменить настройки", callback_data="change_settings")],
            [InlineKeyboardButton("📊 Статистика", callback_data="statistics")],
            [InlineKeyboardButton("🔙 Назад в меню", callback_data="main_menu")]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await update.message.reply_text(
            settings_text,
            parse_mode='HTML',
            reply_markup=reply_markup
        )
    
    async def run(self):
        """Запуск бота"""
        logger.info("Запуск юридического чат-бота...")
        
        # Проверяем подключения
        if not await self.vector_search.health_check():
            logger.error("Ошибка подключения к векторной базе")
            return
        
        if not await self.llm_service.health_check():
            logger.error("Ошибка подключения к LLM сервису")
            return
        
        logger.info("Все сервисы подключены успешно")
        
        # Запускаем бота
        await self.application.initialize()
        await self.application.start()
        await self.application.updater.start_polling()
        
        logger.info("Бот запущен и готов к работе!")
        
        # Ожидаем завершения
        try:
            await asyncio.Event().wait()
        except KeyboardInterrupt:
            logger.info("Получен сигнал завершения...")
        finally:
            await self.application.stop()
            logger.info("Бот остановлен")


async def main():
    """Главная функция"""
    bot = LegalChatBot()
    await bot.run()


if __name__ == "__main__":
    asyncio.run(main())
