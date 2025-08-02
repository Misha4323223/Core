import streamlit as st
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from neural_network import RussianDialogueNet
from text_processor import RussianTextProcessor
from vocabulary_extended import ExtendedRussianVocabulary
from trainer import ModelTrainer
from data_handler import DialogueDataHandler
import pickle
import os
from datetime import datetime

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'vocabulary' not in st.session_state:
    st.session_state.vocabulary = None
if 'text_processor' not in st.session_state:
    st.session_state.text_processor = None
if 'trainer' not in st.session_state:
    st.session_state.trainer = None
if 'training_history' not in st.session_state:
    st.session_state.training_history = []

st.set_page_config(
    page_title="Русская нейросистема",
    page_icon="🧠",
    layout="wide"
)

st.title("🤖 Умный помощник для русского языка")
st.markdown("**Программа, которая учится понимать и отвечать по-русски**")

# Sidebar for navigation
st.sidebar.title("Навигация")
page = st.sidebar.selectbox(
    "Выберите действие:",
    ["🏠 Главная", "📚 Создать словарь", "🎓 Обучить", "💬 Поговорить", "📊 Анализ"]
)

if page == "🏠 Главная":
    st.header("Добро пожаловать!")
    
    st.markdown("""
    ### Что это за программа?
    Это умный помощник, который учится понимать русский язык и отвечать на вопросы.
    
    ### Как это работает?
    1. **Словарь** - программа знает 5000 русских слов
    2. **Обучение** - показываем ей примеры разговоров (8000 диалогов)
    3. **Общение** - после обучения можно с ней поговорить
    
    ### Что можно делать?
    - Создать словарь русских слов
    - Обучить программу на диалогах
    - Протестировать - задать вопросы и получить ответы
    """)
    
    st.info("💡 Начните с создания словаря в левом меню!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📚 Что умеет")
        st.write("• Понимает русские слова")
        st.write("• Учится на разговорах")
        st.write("• Отвечает на вопросы")
        st.write("• Запоминает контекст")
        
    with col2:
        st.subheader("⚙️ Настройки")
        st.write("• Словарь: 5000 слов")
        st.write("• Обучение: 12 этапов")
        st.write("• Диалоги: 8000 примеров")
        st.write("• Качество: высокое")
    
    # Model status
    st.subheader("Статус компонентов")
    
    status_col1, status_col2, status_col3 = st.columns(3)
    
    with status_col1:
        vocab_status = "✅ Загружен" if st.session_state.vocabulary else "❌ Не создан"
        st.metric("Словарь", vocab_status)
        
    with status_col2:
        model_status = "✅ Создана" if st.session_state.model else "❌ Не создана"
        st.metric("Модель", model_status)
        
    with status_col3:
        trainer_status = "✅ Готов" if st.session_state.trainer else "❌ Не готов"
        st.metric("Тренер", trainer_status)

elif page == "📚 Создать словарь":
    st.header("📚 Создание словаря русских слов")
    
    st.markdown("""
    ### Что такое словарь?
    Словарь - это список всех слов, которые понимает программа. 
    Чем больше слов знает программа, тем лучше она понимает тексты.
    """)
    
    # Vocabulary creation options
    vocab_method = st.radio(
        "Метод создания словаря:",
        ["Загрузить текстовые данные", "Использовать встроенный словарь"]
    )
    
    if vocab_method == "Загрузить текстовые данные":
        uploaded_file = st.file_uploader(
            "Загрузите текстовый файл с русским текстом",
            type=['txt', 'csv']
        )
        
        vocab_size = st.slider("Размер словаря", 1000, 10000, 5000)
        
        if uploaded_file and st.button("Создать словарь"):
            with st.spinner("Создание словаря..."):
                try:
                    # Read file content
                    if uploaded_file.type == "text/plain":
                        content = str(uploaded_file.read(), "utf-8")
                        texts = [content]
                    else:
                        df = pd.read_csv(uploaded_file)
                        # Assume first text column contains dialogues
                        text_column = df.select_dtypes(include=['object']).columns[0]
                        texts = df[text_column].dropna().tolist()
                    
                    # Create vocabulary
                    vocab = ExtendedRussianVocabulary(vocab_size=7000)
                    for text in texts:
                        vocab.add_text(text)
                    
                    # Initialize text processor
                    text_processor = RussianTextProcessor(vocab)
                    
                    # Store in session state
                    st.session_state.vocabulary = vocab
                    st.session_state.text_processor = text_processor
                    
                    st.success(f"Словарь создан! Размер: {len(vocab.word_to_idx)} слов")
                    
                    # Display vocabulary statistics
                    st.subheader("Статистика словаря")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Всего слов", len(vocab.word_to_idx))
                    with col2:
                        st.metric("Уникальных токенов", len(vocab.word_to_idx))
                    with col3:
                        st.metric("Целевой размер", vocab_size)
                    
                except Exception as e:
                    st.error(f"Ошибка при создании словаря: {str(e)}")
    
    else:
        vocab_size = st.slider("Размер словаря", 1000, 10000, 5000)
        
        if st.button("Создать встроенный словарь"):
            with st.spinner("Создание встроенного словаря..."):
                try:
                    vocab = ExtendedRussianVocabulary(vocab_size=7000)
                    
                    text_processor = RussianTextProcessor(vocab)
                    
                    st.session_state.vocabulary = vocab
                    st.session_state.text_processor = text_processor
                    
                    st.success(f"Встроенный словарь создан! Размер: {len(vocab.word_to_idx)} слов")
                    
                except Exception as e:
                    st.error(f"Ошибка при создании словаря: {str(e)}")
    
    # Display current vocabulary info
    if st.session_state.vocabulary:
        st.subheader("Текущий словарь")
        vocab = st.session_state.vocabulary
        
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Размер словаря:** {len(vocab.word_to_idx)} слов")
            st.write(f"**Специальные токены:** {len(vocab.special_tokens)}")
            
        with col2:
            if st.button("Показать примеры слов"):
                sample_words = list(vocab.word_to_idx.keys())[:20]
                st.write("**Примеры слов в словаре:**")
                st.write(", ".join(sample_words))

elif page == "🎓 Обучить":
    st.header("🎓 Обучение программы")
    
    st.markdown("""
    ### Как программа учится?
    Мы показываем программе много примеров разговоров. 
    Она запоминает, как люди обычно отвечают на разные вопросы.
    """)
    
    if not st.session_state.vocabulary:
        st.warning("Сначала создайте словарь в разделе '📚 Создать словарь'")
        st.stop()
    
    # Training parameters
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Параметры обучения")
        epochs = st.slider("Количество эпох", 5, 50, 20)
        batch_size = st.slider("Размер батча", 8, 128, 32)
        learning_rate = st.select_slider(
            "Скорость обучения",
            options=[0.0001, 0.001, 0.01, 0.1],
            value=0.001
        )
        
    with col2:
        st.subheader("Архитектура модели")
        hidden_size = st.slider("Размер скрытого слоя", 64, 512, 256)
        num_layers = st.number_input("Количество слоев", 4, 8, 6)
        dropout_rate = st.slider("Dropout", 0.0, 0.5, 0.1)
    
    # Data upload for training
    st.subheader("Данные для обучения")
    
    data_option = st.radio(
        "Выберите источник данных:",
        ["Сгенерировать автоматически", "Загрузить файл"]
    )
    
    if data_option == "Загрузить файл":
        training_file = st.file_uploader(
            "Загрузите файл с диалогами для обучения",
            type=['txt', 'csv', 'json']
        )
    else:
        st.info("Будет сгенерировано 8000 русских диалогов для обучения")
        training_file = "auto_generated"
    
    # Model initialization
    if st.button("Создать модель"):
        try:
            vocab_size = len(st.session_state.vocabulary.word_to_idx)
            model = RussianDialogueNet(
                vocab_size=vocab_size,
                embedding_dim=128,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout_rate
            )
            
            trainer = ModelTrainer(
                model=model,
                vocabulary=st.session_state.vocabulary,
                text_processor=st.session_state.text_processor,
                learning_rate=learning_rate
            )
            
            st.session_state.model = model
            st.session_state.trainer = trainer
            
            st.success("Модель создана успешно!")
            
            # Display model info
            st.subheader("Информация о модели")
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Всего параметров", f"{total_params:,}")
            with col2:
                st.metric("Обучаемых параметров", f"{trainable_params:,}")
            with col3:
                st.metric("Размер словаря", vocab_size)
                
        except Exception as e:
            st.error(f"Ошибка при создании модели: {str(e)}")
    
    # Training process
    if st.session_state.model and training_file:
        if st.button("Начать обучение"):
            try:
                # Load training data
                data_handler = DialogueDataHandler()
                
                if training_file == "auto_generated":
                    # Генерируем русские диалоги автоматически
                    with st.spinner("Генерация обучающих диалогов..."):
                        dialogues = data_handler.generate_sample_data(num_dialogues=8000)
                        st.success(f"Сгенерировано {len(dialogues)} диалогов для обучения!")
                elif hasattr(training_file, 'type'):
                    if training_file.type == "text/plain":
                        content = str(training_file.read(), "utf-8")
                        dialogues = data_handler.parse_text_dialogues(content)
                    elif training_file.name.endswith('.csv'):
                        df = pd.read_csv(training_file)
                        dialogues = data_handler.parse_csv_dialogues(df)
                    else:
                        st.error("Неподдерживаемый формат файла")
                        st.stop()
                else:
                    st.error("Ошибка с файлом данных")
                    st.stop()
                
                st.write(f"Загружено {len(dialogues)} диалогов")
                
                # Training progress
                progress_bar = st.progress(0)
                status_text = st.empty()
                loss_chart = st.empty()
                
                training_losses = []
                
                # Start training
                for epoch in range(epochs):
                    status_text.text(f"Эпоха {epoch + 1}/{epochs}")
                    
                    epoch_loss = st.session_state.trainer.train_epoch(
                        dialogues, batch_size
                    )
                    
                    training_losses.append(epoch_loss)
                    st.session_state.training_history.append({
                        'epoch': epoch + 1,
                        'loss': epoch_loss,
                        'timestamp': datetime.now()
                    })
                    
                    # Update progress
                    progress = (epoch + 1) / epochs
                    progress_bar.progress(progress)
                    
                    # Update loss chart
                    if len(training_losses) > 1:
                        fig = px.line(
                            x=list(range(1, len(training_losses) + 1)),
                            y=training_losses,
                            title="Потери во время обучения",
                            labels={'x': 'Эпоха', 'y': 'Потери'}
                        )
                        loss_chart.plotly_chart(fig, use_container_width=True)
                
                st.success(f"Обучение завершено! Финальная потеря: {training_losses[-1]:.4f}")
                
                # Показать качественные показатели
                if training_losses[-1] < 2.0:
                    st.success("🎯 Отличное качество обучения!")
                elif training_losses[-1] < 4.0:
                    st.warning("⚠️ Хорошее качество, можно обучить дольше")
                else:
                    st.error("❌ Низкое качество, нужно больше эпох или данных")
                
                # Save model
                model_path = "trained_model.pkl"
                with open(model_path, 'wb') as f:
                    pickle.dump({
                        'model': st.session_state.model.state_dict(),
                        'vocabulary': st.session_state.vocabulary,
                        'text_processor': st.session_state.text_processor,
                        'training_history': st.session_state.training_history
                    }, f)
                
                st.info(f"Модель сохранена в {model_path}")
                
            except Exception as e:
                st.error(f"Ошибка при обучении: {str(e)}")
    
    # Load existing model
    st.subheader("Загрузить обученную модель")
    if st.button("Загрузить модель"):
        try:
            if os.path.exists("trained_model.pkl"):
                with open("trained_model.pkl", 'rb') as f:
                    saved_data = pickle.load(f)
                
                # Reconstruct model
                vocab_size = len(saved_data['vocabulary'].word_to_idx)
                model = RussianDialogueNet(
                    vocab_size=vocab_size,
                    embedding_dim=128,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=dropout_rate
                )
                model.load_state_dict(saved_data['model'])
                
                st.session_state.model = model
                st.session_state.vocabulary = saved_data['vocabulary']
                st.session_state.text_processor = saved_data['text_processor']
                st.session_state.training_history = saved_data.get('training_history', [])
                
                st.success("Модель успешно загружена!")
            else:
                st.error("Файл модели не найден")
        except Exception as e:
            st.error(f"Ошибка при загрузке модели: {str(e)}")

elif page == "💬 Поговорить":
    st.header("💬 Поговорить с программой")
    
    st.markdown("""
    ### Что здесь можно делать?
    После обучения можно задавать программе вопросы и получать ответы.
    Это как чат с умным собеседником.
    """)
    
    if not st.session_state.model:
        st.warning("Сначала создайте и обучите модель")
        st.stop()
    
    st.subheader("Генерация ответов")
    
    # Input for testing
    user_input = st.text_area(
        "Введите сообщение для генерации ответа:",
        placeholder="Привет, как дела?"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        max_length = st.slider("Максимальная длина ответа", 10, 200, 50)
    with col2:
        temperature = st.slider("Температура генерации", 0.1, 1.0, 0.3)
    
    if st.button("Сгенерировать ответ") and user_input:
        try:
            with st.spinner("Генерация ответа..."):
                # Tokenize input
                tokens = st.session_state.text_processor.tokenize(user_input)
                
                # Улучшенная генерация ответа
                input_tensor = torch.tensor(tokens).unsqueeze(0)
                
                # Используем новый метод генерации
                generated_tensor = st.session_state.model.generate(
                    input_tensor, 
                    max_length=max_length,
                    temperature=temperature,
                    do_sample=True,
                    top_k=40,
                    top_p=0.8
                )
                
                # Извлекаем только новые токены (без входного текста)
                generated_tokens = generated_tensor[0, len(tokens):].tolist()
                
                # Декодируем ответ
                response = st.session_state.vocabulary.decode(generated_tokens)
                
                st.subheader("Результат:")
                st.write(f"**Вход:** {user_input}")
                st.write(f"**Ответ:** {response}")
                
        except Exception as e:
            st.error(f"Ошибка при генерации: {str(e)}")
    
    # Batch testing
    st.subheader("Пакетное тестирование")
    test_file = st.file_uploader(
        "Загрузите файл с тестовыми диалогами",
        type=['txt', 'csv']
    )
    
    if test_file and st.button("Тестировать на файле"):
        try:
            # Load test data
            if test_file.type == "text/plain":
                content = str(test_file.read(), "utf-8")
                test_inputs = content.strip().split('\n')
            else:
                df = pd.read_csv(test_file)
                test_inputs = df.iloc[:, 0].tolist()
            
            st.write(f"Тестирование на {len(test_inputs)} примерах...")
            
            results = []
            progress_bar = st.progress(0)
            
            for i, test_input in enumerate(test_inputs[:10]):  # Limit to 10 for demo
                if test_input.strip():
                    tokens = st.session_state.text_processor.tokenize(test_input)
                    
                    # Generate response (simplified)
                    with torch.no_grad():
                        input_tensor = torch.tensor(tokens).unsqueeze(0)
                        output = st.session_state.model(input_tensor)
                        
                        # Simple response generation
                        generated_tokens = torch.argmax(output, dim=-1).squeeze().tolist()
                        if isinstance(generated_tokens, int):
                            generated_tokens = [generated_tokens]
                        
                        response = st.session_state.text_processor.detokenize(generated_tokens[:20])
                        
                        results.append({
                            'input': test_input,
                            'output': response
                        })
                
                progress_bar.progress((i + 1) / min(len(test_inputs), 10))
            
            # Display results
            st.subheader("Результаты тестирования")
            for i, result in enumerate(results):
                with st.expander(f"Пример {i + 1}"):
                    st.write(f"**Вход:** {result['input']}")
                    st.write(f"**Выход:** {result['output']}")
                    
        except Exception as e:
            st.error(f"Ошибка при пакетном тестировании: {str(e)}")

elif page == "📊 Анализ":
    st.header("📊 Анализ и статистика")
    
    st.markdown("""
    ### Что показывает анализ?
    Здесь можно посмотреть, насколько хорошо обучилась программа
    и какие результаты она показывает.
    """)
    
    if st.session_state.training_history:
        st.subheader("История обучения")
        
        # Convert to DataFrame for analysis
        df = pd.DataFrame(st.session_state.training_history)
        
        # Loss chart
        fig = px.line(
            df, x='epoch', y='loss',
            title='Потери во время обучения',
            labels={'epoch': 'Эпоха', 'loss': 'Потери'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Training statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Всего эпох", len(df))
        with col2:
            st.metric("Финальные потери", f"{df['loss'].iloc[-1]:.4f}")
        with col3:
            st.metric("Лучшие потери", f"{df['loss'].min():.4f}")
        with col4:
            improvement = ((df['loss'].iloc[0] - df['loss'].iloc[-1]) / df['loss'].iloc[0] * 100)
            st.metric("Улучшение", f"{improvement:.1f}%")
        
        # Detailed training log
        if st.checkbox("Показать детальный лог"):
            st.dataframe(df)
    
    else:
        st.info("История обучения пока пуста. Обучите модель для просмотра статистики.")
    
    # Model analysis
    if st.session_state.model:
        st.subheader("Анализ модели")
        
        # Model parameters
        total_params = sum(p.numel() for p in st.session_state.model.parameters())
        trainable_params = sum(p.numel() for p in st.session_state.model.parameters() if p.requires_grad)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Всего параметров", f"{total_params:,}")
        with col2:
            st.metric("Обучаемых параметров", f"{trainable_params:,}")
        with col3:
            model_size_mb = total_params * 4 / (1024 * 1024)  # Assuming float32
            st.metric("Размер модели", f"{model_size_mb:.1f} MB")
        
        # Layer information
        if st.checkbox("Показать архитектуру модели"):
            st.code(str(st.session_state.model))
    
    # Vocabulary analysis
    if st.session_state.vocabulary:
        st.subheader("Анализ словаря")
        
        vocab = st.session_state.vocabulary
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Размер словаря", len(vocab.word_to_idx))
            st.metric("Специальные токены", len(vocab.special_tokens))
        
        with col2:
            # Most common words analysis could be added here
            if hasattr(vocab, 'word_freq'):
                st.metric("Уникальных слов", len(vocab.word_freq))
        
        if st.checkbox("Показать примеры токенов"):
            sample_words = list(vocab.word_to_idx.keys())[:50]
            st.write("**Примеры токенов в словаре:**")
            st.write(", ".join(sample_words))

# Footer
st.markdown("---")
st.markdown("**Русская нейросистема диалогов** - 6-слойная архитектура для обработки русского языка")
