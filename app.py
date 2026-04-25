"""
CarbonHero - Gamified Carbon Footprint Tracker
Author: AI Assistant
Date: 2025-02-04
Description: Single-file Flask application with SQLite database, 
             ML-powered insights, and Duolingo-style gamification
"""

import os
from datetime import datetime, timedelta
from flask import Flask, render_template, redirect, url_for, request, flash, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from flask_bootstrap import Bootstrap5
from flask_wtf import FlaskForm
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from wtforms import StringField, PasswordField, SubmitField, SelectField, FloatField, IntegerField, TextAreaField
from wtforms.validators import DataRequired, Email, Length, ValidationError
import numpy as np
from sklearn.linear_model import LinearRegression
import google.generativeai as genai
import speech_recognition as sr
import json
import re

# Initialize Flask app
app = Flask(__name__, 
    static_folder='static',
    template_folder='templates',
    instance_relative_config=True)

# Configuration
app.config.update(
    SECRET_KEY=os.environ.get('SECRET_KEY', 'dev_key_123'),
    SQLALCHEMY_DATABASE_URI='sqlite:///carbonhero.db',
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    BOOTSTRAP_BOOTSWATCH_THEME='minty'
)

# Initialize extensions
bootstrap = Bootstrap5(app)
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# Gemini AI Configuration
GOOGLE_API_KEY = "AIzaSyArMzS78zIRwGlPDFED3U6Gb_et0wER5p4"  # Replace with your actual API key
genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel('gemini-2.5-flash')

# --------------------
# 1. DATABASE MODELS
# --------------------
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))
    streak = db.Column(db.Integer, default=0)
    last_login = db.Column(db.DateTime)
    total_points = db.Column(db.Integer, default=0)
    carbon_score = db.Column(db.Float, default=0)
    achievements = db.relationship('Achievement', backref='user', lazy=True)
    carbon_logs = db.relationship('CarbonLog', backref='user', lazy=True)

class CarbonLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    date = db.Column(db.DateTime, default=datetime.utcnow)
    activity_type = db.Column(db.String(100))
    description = db.Column(db.Text)
    transport_type = db.Column(db.String(50))
    distance = db.Column(db.Float)
    energy_usage = db.Column(db.Float)
    diet_type = db.Column(db.String(50))
    transport_emissions = db.Column(db.Float)
    energy_emissions = db.Column(db.Float)
    diet_emissions = db.Column(db.Float)
    custom_activity = db.Column(db.Text)
    ai_calculated_emissions = db.Column(db.Float)
    total_emissions = db.Column(db.Float)

class Achievement(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    badge_type = db.Column(db.String(50))
    date_earned = db.Column(db.DateTime, default=datetime.utcnow)

class EnvironmentalNews(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200))
    description = db.Column(db.Text)
    source = db.Column(db.String(200))
    url = db.Column(db.String(500))
    date_added = db.Column(db.DateTime, default=datetime.utcnow)
# --------------------
# 2. FORMS
# --------------------
class SignupForm(FlaskForm):
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[
        DataRequired(),
        Length(min=8, message="Password must be at least 8 characters"),
    ])
    submit = SubmitField('Sign Up')

    def validate_password(self, field):
        if not any(c.isupper() for c in field.data):
            raise ValidationError('Password must contain at least one uppercase letter')
        if not any(c.isdigit() for c in field.data):
            raise ValidationError('Password must contain at least one number')
        if not any(c in '!@#$%^&*' for c in field.data):
            raise ValidationError('Password must contain at least one special character (!@#$%^&*)')

class LoginForm(FlaskForm):
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired()])
    submit = SubmitField('Log In')

class CarbonEntryForm(FlaskForm):
    transport_type = SelectField('Transport Type', choices=[
        ('car', 'Car'), 
        ('bus', 'Bus'), 
        ('train', 'Train'),
        ('bike', 'Bicycle'),
        ('walk', 'Walking')
    ])
    distance = FloatField('Distance (km)', validators=[DataRequired()])
    energy_usage = FloatField('Energy Usage (kWh)', validators=[DataRequired()])
    diet_type = SelectField('Diet Type', choices=[
        ('meat', 'Meat Heavy'),
        ('mixed', 'Mixed Diet'),
        ('vegetarian', 'Vegetarian'),
        ('vegan', 'Vegan')
    ])
    custom_activity = TextAreaField('Custom Activity Description')
    submit = SubmitField('Log Activity')

# --------------------
# 3. AI/ML COMPONENTS
# --------------------
class CarbonPredictor:
    def __init__(self):
        self.model = LinearRegression()
        # Mock training data (would use real data in production)
        X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
        y = np.array([10, 20, 30, 40])
        self.model.fit(X, y)
    
    def predict_reduction(self, features):
        return self.model.predict([features])[0]

def calculate_ai_emissions(activity_description):
    prompt = f"""
    Analyze the following activity and extract the primary factor contributing to carbon emissions.
    Activity: "{activity_description}"
    
    If the activity does not make sense or lacks specific quantitative details (e.g., "I drove" instead of "I drove 10 km", or "eating" instead of "eating 200g of beef"), return a JSON object with exactly this key:
    {{ "category": "invalid" }}

    Otherwise, return a JSON object with exactly these keys:
    - "category": Choose the closest match from: [electricity, natural_gas, heating_oil, petrol, diesel, bus, train, bike, walk, air_short, air_medium, air_long, beef, pork, chicken, dairy, plant_food, landfill, recycled, water, other]
    - "quantity": A numerical value representing the amount consumed or distance traveled.
    - "unit": The unit of measurement (e.g., "kWh", "liter", "km", "kg").

    Return ONLY the raw JSON object, without any markdown formatting or code blocks.
    """
    
    try:
        response = model.generate_content(prompt)
        text = response.text.strip()
        # Clean up JSON markdown if present
        if text.startswith("```json"):
            text = text[7:-3].strip()
        elif text.startswith("```"):
            text = text[3:-3].strip()
            
        data = json.loads(text)
        category = data.get("category", "other")
        
        if category == "invalid":
            return -1.0
            
        quantity = float(data.get("quantity", 1.0))
        
        # Standard Emission Factors
        factors = {
            "electricity": 0.417,     # kg CO2 per kWh
            "natural_gas": 2.15,      # kg CO2 per cubic meter
            "heating_oil": 3.15,      # kg CO2 per liter
            "petrol": 2.31,           # kg CO2 per liter
            "diesel": 2.68,           # kg CO2 per liter
            "bus": 0.1,               # kg CO2 per passenger-km
            "train": 0.05,            # kg CO2 per passenger-km
            "bike": 0.0,              # kg CO2 per km
            "walk": 0.0,              # kg CO2 per km
            "air_short": 0.25,        # kg CO2 per km
            "air_medium": 0.18,       # kg CO2 per km
            "air_long": 0.15,         # kg CO2 per km
            "beef": 26.5,             # kg CO2 per kg
            "pork": 6.1,              # kg CO2 per kg
            "chicken": 4.5,           # kg CO2 per kg
            "dairy": 1.5,             # kg CO2 per kg
            "plant_food": 0.5,        # kg CO2 per kg
            "landfill": 0.5,          # kg CO2 per kg
            "recycled": 0.1,          # kg CO2 per kg
            "water": 0.3,             # kg CO2 per cubic meter
            "other": 1.0              # Default baseline
        }
        
        factor = factors.get(category, 1.0)
        emissions = factor * quantity
        # Ensure reasonable range (0.1 to 1000 kg CO2)
        emissions = max(0.1, min(1000, emissions))
        return round(emissions, 2)
        
    except Exception as e:
        print(f"AI Calculation Error: {str(e)}")
        return -1.0  # Default fallback value

def speech_to_text():
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            print("Listening...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            audio = recognizer.listen(source, timeout=15, phrase_time_limit=15)
            text = recognizer.recognize_google(audio)
            return text
    except Exception as e:
        print(f"Speech Recognition Error: {str(e)}")
        return None

def fetch_environmental_news():
    """
    Fetches real-time environmental news using Google News RSS feed and returns structured news items.
    """
    import urllib.request
    import xml.etree.ElementTree as ET
    import re
    
    try:
        url = 'https://news.google.com/rss/search?q=environment+climate&hl=en-US&gl=US&ceid=US:en'
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            xml_data = response.read()
            
        root = ET.fromstring(xml_data)
        news_items = []
        
        for item in root.findall('.//item')[:5]:
            title = item.find('title').text
            description = item.find('description').text
            
            # Clean HTML tags and truncate description
            description = re.sub('<[^<]+>', '', description)
            description = description[:200] + '...' if len(description) > 200 else description
            
            source = item.find('source').text if item.find('source') is not None else "Google News"
            link = item.find('link').text if item.find('link') is not None else "#"
            
            news_items.append({
                'title': title,
                'description': description,
                'source': source,
                'url': link
            })
            
        if len(news_items) > 0:
            return news_items
            
        return None
    except Exception as e:
        print(f"News Fetch Error: {str(e)}")
        return None
# --------------------
# 4. HELPER FUNCTIONS
# --------------------
@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

def update_streak(user):
    now = datetime.utcnow()
    today = now.date()
    
    if user.last_login:
        last_login_date = user.last_login.date()
        diff = (today - last_login_date).days
        
        if diff == 1:
            user.streak = (user.streak or 0) + 1
        elif diff > 1:
            user.streak = 1
    else:
        user.streak = 1
        
    user.last_login = now
    db.session.commit()

ALL_ACHIEVEMENTS = [
    {'id': 'first_log', 'icon': 'first_log_badge_1774423766568.png', 'title': 'First Log', 'desc': 'Logged your first activity.', 'locked_desc': 'Log your first activity to unlock.'},
    {'id': 'bike_hero', 'icon': 'bike_hero_badge_1774423787778.png', 'title': 'Bike Hero', 'desc': 'Used a zero-emission bicycle.', 'locked_desc': 'Log a bicycle trip to unlock.'},
    {'id': 'energy_saver', 'icon': 'energy_saver_badge_1774423806437.png', 'title': 'Energy Saver', 'desc': 'Kept daily energy usage < 5 kWh.', 'locked_desc': 'Keep daily energy under 5 kWh to unlock.'},
    {'id': 'week_streak', 'icon': 'week_streak_badge_1774423836390.png', 'title': '1-Week Streak', 'desc': '7 consecutive tracking days.', 'locked_desc': 'Maintain a tracking streak for 7 days.'},
    {'id': 'earth_guardian', 'icon': 'earth_guardian_badge_1774423856409.png', 'title': 'Earth Guardian', 'desc': 'Offset over 50kg of CO2.', 'locked_desc': 'Offset 50kg of CO2 to unlock.'},
    {'id': 'dedicated_tracker','icon': 'dedicated_tracker_badge_1774423878367.png', 'title': 'Dedicated Tracker', 'desc': 'Logged 10+ sustainable actions.', 'locked_desc': 'Log 10 activities to unlock.'}
]

def get_user_achievements(user):
    carbon_logs = CarbonLog.query.filter_by(user_id=user.id).all()
    user_unlocked_ids = set()
    
    if len(carbon_logs) > 0:
        user_unlocked_ids.add('first_log')
    
    if any(log.transport_type == 'bike' for log in carbon_logs):
        user_unlocked_ids.add('bike_hero')
        
    energy_logs = [log for log in carbon_logs if log.energy_usage is not None and log.energy_usage < 5.0]
    if len(energy_logs) > 0:
        user_unlocked_ids.add('energy_saver')
        
    if user.streak and user.streak >= 7:
        user_unlocked_ids.add('week_streak')
        
    if user.carbon_score and user.carbon_score >= 50:
        user_unlocked_ids.add('earth_guardian')
        
    if len(carbon_logs) >= 10:
        user_unlocked_ids.add('dedicated_tracker')
        
    results = []
    for ach in ALL_ACHIEVEMENTS:
        ach_copy = ach.copy()
        ach_copy['unlocked'] = (ach['id'] in user_unlocked_ids)
        results.append(ach_copy)
        
    return results

EMISSION_FACTORS = {
    'transport': {
        'car': 0.192,
        'bus': 0.089,
        'train': 0.041,
        'bike': 0,
        'walk': 0
    },
    'diet': {
        'meat': 3.3,
        'mixed': 2.5,
        'vegetarian': 1.7,
        'vegan': 1.0
    },
    'energy': 0.92  # kg CO2 per kWh
}

def calculate_emissions(form_data):
    transport = EMISSION_FACTORS['transport'][form_data['transport_type']] * form_data['distance']
    diet = EMISSION_FACTORS['diet'][form_data['diet_type']]
    energy = EMISSION_FACTORS['energy'] * form_data['energy_usage']
    return transport, energy, diet, transport + energy + diet

# --------------------
# 5. ROUTES
# --------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    form = SignupForm()
    if form.validate_on_submit():
        if User.query.filter_by(email=form.email.data).first():
            flash('Email already registered', 'danger')
            return redirect(url_for('signup'))
        
        hashed_pw = generate_password_hash(form.password.data)
        new_user = User(email=form.email.data, password=hashed_pw)
        db.session.add(new_user)
        db.session.commit()
        flash('Account created successfully! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('signup.html', form=form)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data).first()
        if user and check_password_hash(user.password, form.password.data):
            login_user(user)
            update_streak(user)
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        flash('Invalid email or password', 'danger')
    
    return render_template('login.html', form=form)

@app.route('/dashboard')
@login_required
def dashboard():
    carbon_logs = CarbonLog.query.filter_by(user_id=current_user.id)\
        .order_by(CarbonLog.date.desc()).limit(30).all()
    
    total_emissions = sum(log.total_emissions for log in carbon_logs) if carbon_logs else 0
    average_emissions = total_emissions / len(carbon_logs) if carbon_logs else 0
    
    features = [average_emissions, current_user.streak]
    predicted_reduction = carbon_ai.predict_reduction(features)
    
    achievements = get_user_achievements(current_user)
    
    # Impact equivalents (trees planted - rough avg 20kg per tree)
    trees_equivalent = (current_user.carbon_score or 0) / 20.0
    miles_avoided = (current_user.carbon_score or 0) * 2.5
    
    # Chart Data (Category Donut)
    transport_total = sum((log.transport_emissions or 0) for log in carbon_logs)
    energy_total = sum((log.energy_emissions or 0) for log in carbon_logs)
    diet_total = sum((log.diet_emissions or 0) for log in carbon_logs)
    other_total = total_emissions - (transport_total + energy_total + diet_total)
    if other_total < 0: other_total = 0
    
    # Chart Data (Trend Line - last 7 entries)
    trend_dates = []
    trend_values = []
    recent_logs = sorted(carbon_logs[:7], key=lambda x: x.date)
    for log in recent_logs:
        trend_dates.append(log.date.strftime('%m/%d'))
        trend_values.append(round(log.total_emissions, 2))
        
    return render_template('dashboard.html',
                         carbon_logs=carbon_logs[:10],
                         total_emissions=total_emissions,
                         average_emissions=average_emissions,
                         predicted_reduction=predicted_reduction,
                         carbon_score=current_user.carbon_score or 0,
                         streak=current_user.streak or 0,
                         points=current_user.total_points or 0,
                         achievements=achievements,
                         trees_equivalent=trees_equivalent,
                         miles_avoided=miles_avoided,
                         chart_categories=[round(transport_total, 2), round(energy_total, 2), round(diet_total, 2), round(other_total, 2)],
                         chart_dates=trend_dates,
                         chart_emissions=trend_values)

@app.route('/log-entry', methods=['GET', 'POST'])
@login_required
def log_entry():
    form = CarbonEntryForm()
    if request.method == 'POST':
        try:
            if 'voice_input' in request.form:
                activity_text = request.form.get('voice_transcript')
                if activity_text:
                    try:
                        ai_emissions = calculate_ai_emissions(activity_text)
                        if ai_emissions < 0:
                            flash('Activity unclear. Please provide specific details like distance, quantity, or duration.', 'warning')
                            return redirect(url_for('log_entry'))
                        else:
                            new_log = CarbonLog(
                                user_id=current_user.id,
                                activity_type='voice_input',
                                description=activity_text,
                                ai_calculated_emissions=ai_emissions,
                                total_emissions=ai_emissions
                            )
                            db.session.add(new_log)
                            current_user.total_points += 10
                            current_user.carbon_score += ai_emissions
                            db.session.commit()
                            flash(f'Voice activity logged successfully! Estimated emissions: {ai_emissions:.2f} kg CO₂', 'success')
                            return redirect(url_for('dashboard'))
                    except Exception as e:
                        db.session.rollback()
                        flash(f'Error processing voice input: {str(e)}', 'danger')
                        return redirect(url_for('log_entry'))
                else:
                    flash('No voice input received. Please check your mic and try again.', 'warning')
                    return redirect(url_for('log_entry'))


            elif 'custom_activity' in request.form:
                activity_text = request.form['custom_activity']
                if activity_text:
                    ai_emissions = calculate_ai_emissions(activity_text)
                    if ai_emissions < 0:
                        flash('Activity unclear. Please provide specific details like distance, quantity, or duration.', 'warning')
                    else:
                        new_log = CarbonLog(
                            user_id=current_user.id,
                            activity_type='custom',
                            description=activity_text,
                            ai_calculated_emissions=ai_emissions,
                            total_emissions=ai_emissions
                        )
                        db.session.add(new_log)
                        current_user.total_points += 10
                        current_user.carbon_score += ai_emissions
                        db.session.commit()
                        flash(f'Custom activity logged successfully! Estimated emissions: {ai_emissions:.2f} kg CO₂', 'success')
                else:
                    flash('Please provide a description of your activity.', 'warning')

            else:
                transport_emissions, energy_emissions, diet_emissions, total = calculate_emissions(form.data)
                new_log = CarbonLog(
                    user_id=current_user.id,
                    transport_type=form.transport_type.data,
                    distance=form.distance.data,
                    energy_usage=form.energy_usage.data,
                    diet_type=form.diet_type.data,
                    transport_emissions=transport_emissions,
                    energy_emissions=energy_emissions,
                    diet_emissions=diet_emissions,
                    total_emissions=total
                )
                db.session.add(new_log)
                current_user.total_points += 10
                current_user.carbon_score += total
                db.session.commit()
                flash(f'Activity logged successfully! Total emissions: {total:.2f} kg CO₂', 'success')
            
            return redirect(url_for('dashboard'))
            
        except Exception as e:
            db.session.rollback()
            flash(f'Error logging activity: {str(e)}', 'danger')
    
    return render_template('log_entry.html', form=form)
@app.route('/leaderboard')
@login_required
def leaderboard():
    users = User.query.order_by(User.total_points.desc()).limit(10).all()
    current_user_rank = db.session.query(User).filter(User.total_points > current_user.total_points).count() + 1
    next_rank_user = User.query.filter(User.total_points > current_user.total_points)\
        .order_by(User.total_points.asc()).first()
    points_to_next_rank = next_rank_user.total_points - current_user.total_points if next_rank_user else 0
    weekly_progress = min(100, (current_user.total_points % 100))
    
    achievements = get_user_achievements(current_user)
    return render_template('leaderboard.html',
                         users=users,
                         current_user_rank=current_user_rank,
                         points_to_next_rank=points_to_next_rank,
                         weekly_progress=weekly_progress,
                         achievements=achievements)
@app.route('/news')
@login_required
def environmental_news():
    try:
        news_items = fetch_environmental_news()
        if not news_items:
            raise Exception("No news items retrieved")
        
        # Store news items in database
        for item in news_items:
            news_entry = EnvironmentalNews(
                title=item['title'],
                description=item['description'],
                source=item['source'],
                url=item['url'],
                date_added=datetime.utcnow()
            )
            db.session.add(news_entry)
        db.session.commit()
        
        # Get the latest news from database
        latest_news = EnvironmentalNews.query.order_by(
            EnvironmentalNews.date_added.desc()
        ).limit(5).all()
        
        return render_template('news.html', 
                             news_items=latest_news,
                             fetch_time=datetime.utcnow())
    except Exception as e:
        print(f"News Error: {str(e)}")
        # Fallback to database if API fails
        latest_news = EnvironmentalNews.query.order_by(
            EnvironmentalNews.date_added.desc()
        ).limit(5).all()
        
        if latest_news:
            return render_template('news.html', 
                                 news_items=latest_news,
                                 fetch_time=latest_news[0].date_added if latest_news else datetime.utcnow())
        else:
            flash('Unable to fetch news at this time. Please try again later.', 'warning')
            return render_template('news.html', news_items=[], fetch_time=None)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory(app.static_folder, filename)

# --------------------
# 6. ERROR HANDLERS
# --------------------
@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_server_error(e):
    return render_template('500.html'), 500

# --------------------
# 7. APP INITIALIZATION
# --------------------
carbon_ai = CarbonPredictor()

def initialize_database():
    with app.app_context():
        # Create all tables
        db.create_all()
        
        # Add initial news entries if none exist
        if not EnvironmentalNews.query.first():
            try:
                news_items = fetch_environmental_news()
                if news_items:
                    for item in news_items:
                        news_entry = EnvironmentalNews(
                            title=item['title'],
                            description=item['description'],
                            source=item.get('source', 'Google News'),
                            url=item.get('url', '#')
                        )
                        db.session.add(news_entry)
                    db.session.commit()
            except Exception as e:
                print(f"Initial news fetch error: {str(e)}")

def create_app():
    # Create instance directory if it doesn't exist
    if not os.path.exists('instance'):
        os.makedirs('instance')
    
    # Initialize database
    initialize_database()
    
    return app

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True)
