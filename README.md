# 🌸 FitForge — Your Personal Fitness App

A complete mobile-friendly fitness tracker built as a single HTML file.  
No app store. No installation. No internet needed (except for AI Coach).  
Works on **any phone, tablet, or computer** — just open the file.

---

## 📱 What's Inside

### Screens
| Screen | What it does |
|--------|-------------|
| **Home** | Daily activity rings, hydration tracker, today's plan preview, streak counter, cycle phase banner |
| **Planner** | Plan each day's workout by type, add exercises with sets/reps/weight/rest time and YouTube links |
| **Log** | Start active workout sessions, log cardio, view full history with diary entries |
| **Body** | Weight & measurements tracker, BMI, full cycle calendar, period predictions |
| **Channels** | Save your YouTube channels by workout type — HIIT, Pilates, Arms, Dance etc. |
| **AI Coach** | Claude-powered fitness coach that knows your cycle phase, stats, and saved channels |

### Features
- ✅ Custom exercise plans per day with checkboxes
- ✅ Per-set rest timer (auto-starts when you tick a set)
- ✅ Sound + vibration when rest ends
- ✅ "Set 2 of 4" progress shown on every set
- ✅ YouTube links per exercise (embeds in-app)
- ✅ Your own YouTube channel manager (no code editing)
- ✅ Cycle tracker with period predictions, fertile window, ovulation
- ✅ Cycle-synced workout suggestions per day
- ✅ Post-workout diary (mood, notes, energy rating)
- ✅ Workout templates (save & reuse sessions)
- ✅ Weekly review with diary summary and next-week cycle forecast
- ✅ Personal bests / PR tracking
- ✅ Nutrition & macro tracking
- ✅ Body measurements & weight chart
- ✅ Water intake tracker
- ✅ All data saved locally on your device

---

## 🚀 How to Use — Android (Recommended)

### Option A: Save directly to your phone (easiest)

1. **Send the file to your phone** — pick one of these ways:
   - **WhatsApp/Telegram yourself**: open WhatsApp → your own chat → attach file → send `fitforge_v3.html`
   - **Google Drive**: upload to drive.google.com → open on phone → download
   - **Email yourself**: attach the file and open the email on your phone
   - **USB cable**: connect phone to computer → copy file to Downloads folder

2. **Open the file on Android**:
   - Go to your **Files** app (or My Files)
   - Find `fitforge_v3.html` in Downloads
   - Tap it → it will open in **Chrome** browser

3. **Add to Home Screen** (makes it feel like a real app):
   - In Chrome, tap the **three dots menu** (⋮) in the top right
   - Tap **"Add to Home screen"**
   - Give it a name like "FitForge" → tap Add
   - It now appears on your home screen with an icon, launches fullscreen like a real app ✨

> **That's it!** No Play Store, no installation, no account needed.

---

### Option B: Use via Google Drive (always accessible)

1. Upload `fitforge_v3.html` to [drive.google.com](https://drive.google.com)
2. On your phone, open the Google Drive app
3. Find the file → tap the three dots → **Open with Chrome**
4. Add to home screen as above

---

if not then go to https://app.netlify.com/drop

## 💻 How to Use — Computer

Just double-click `fitforge_v3.html` — it opens in your browser like a website.  
Works in Chrome, Firefox, Edge, Safari.

---

## 🤖 AI Coach Setup

The AI Coach uses Claude (by Anthropic). It works automatically — no API key needed when using the app through Claude.ai.

If you're running this file **on your own device directly**, the AI Coach needs an Anthropic API key:

1. Go to [console.anthropic.com](https://console.anthropic.com) and create a free account
2. Go to API Keys → Create Key → copy it
3. Open `fitforge_v3.html` in a text editor (Notepad on Windows, TextEdit on Mac)
4. Find this line (near the bottom, in the `sendAI` function):
   ```
   headers: { 'Content-Type': 'application/json' }
   ```
5. Add your key:
   ```
   headers: { 'Content-Type': 'application/json', 'x-api-key': 'YOUR_KEY_HERE', 'anthropic-version': '2023-06-01' }
   ```
6. Save the file

> **Note:** Free tier gives you enough credits for plenty of AI coaching sessions.

---

## 📲 Step-by-Step: Sending to Your Android Phone

### Via WhatsApp (quickest)
```
1. Open WhatsApp on your computer
2. Click your own name/number in chats (or create a "Saved Messages" chat)
3. Click the paperclip (attach) → Document
4. Select fitforge_v3.html
5. Send it
6. On your phone, tap the file in WhatsApp → it downloads
7. Go to Files app → Downloads → tap fitforge_v3.html
8. Opens in Chrome ✓
```

### Via Google Drive
```
1. Go to drive.google.com on your computer
2. Click "+ New" → File Upload
3. Select fitforge_v3.html → Upload
4. On your phone, open Google Drive app
5. Find the file → tap ⋮ → Open with → Chrome
```

### Via USB Cable
```
1. Connect phone to computer with USB cable
2. On phone: allow "File Transfer" when prompted
3. On computer: open File Explorer → your phone → Internal Storage → Download
4. Copy fitforge_v3.html into that folder
5. On phone: open Files app → Downloads → tap the file
```

### Via Email
```
1. Open your email (Gmail, Outlook etc.)
2. Compose a new email to yourself
3. Attach fitforge_v3.html
4. Send it
5. Open the email on your phone → tap the attachment → download → open
```

---

## 🏠 Adding to Android Home Screen (detailed)

Once the file is open in Chrome on your phone:

```
1. Tap the ⋮ three-dot menu in Chrome (top right)
2. Scroll down and tap "Add to Home screen"
3. Edit the name if you want (e.g. "FitForge 🌸")
4. Tap "Add"
5. A popup asks where to place it — tap "Add to Home screen"
6. Done! It's now on your home screen.
```

When you tap the icon it opens **fullscreen** — no browser address bar, no tabs. It looks and feels exactly like a real app.

---

## 💾 Your Data

- Everything is saved in your **browser's local storage** automatically
- Data stays on your device — nothing is sent to any server
- If you clear your browser data/cache, your FitForge data will be lost
  - **To back up**: see the Backup section below

### Backing Up Your Data
Since everything is in local storage, to back up:
1. Open FitForge in Chrome
2. Open Chrome DevTools: tap ⋮ → More tools → Developer tools (on desktop)
3. Application → Local Storage → find `ffv3_*` keys
4. Copy the values to a text file

*A proper export/import feature can be added in a future update.*

---

## 📋 First Time Setup Checklist

When you open FitForge for the first time, do these in order:

- [ ] **Log your body metrics** → Body tab → "+ Log" → enter weight and height (needed for BMI)
- [ ] **Set up your cycle** → Body tab → "🌸 Cycle" → enter your last period start date, cycle length
- [ ] **Add your YouTube channels** → Channels tab → "+ Add" → add your favourites, or tap "+ Add" on the suggestions
- [ ] **Create your first day plan** → Planner tab → tap today → "+ Plan Arm Day" (or whatever the cycle suggests)
- [ ] **Add exercises to the plan** → tap "+ Add Exercise" → enter name, sets, reps, rest time, optional YouTube link
- [ ] **Start your first workout** → Log tab → "▶ Start" → name it → begin!

---

## 🔧 No Commands Needed

This app is a single HTML file. There is:
- **No server to run**
- **No npm install**
- **No build step**
- **No backend**
- **No database**
- **No account**

Just open the file. That's it.

---

## 📁 Files

```
fitforge_v3.html    ← The entire app (108KB, single file)
README.md           ← This guide
```

---

## 🌸 Tips

- **Cycle suggestions**: set up your cycle dates first — the Planner will then suggest the right workout type for each day automatically
- **Rest timer**: when you tick a set ✓ during a workout, the rest timer starts automatically with the time you saved for that exercise
- **Templates**: after a great workout, tap "Save as Template" — next time load it and all exercises + rest times are pre-filled
- **AI Coach**: ask it anything like "what should I do today?" — it knows your cycle phase and your saved YouTube channels and will suggest from them first
- **YouTube links**: you can paste any YouTube video link onto an exercise in your plan — it embeds directly in the app when you tap it

---

## ❓ Troubleshooting

| Problem | Solution |
|---------|----------|
| File opens as text instead of app | Make sure filename ends in `.html`, not `.html.txt` |
| AI Coach not working | Check internet connection; AI needs internet |
| Data disappeared | Don't clear browser storage/cache; consider using Drive to always open the same copy |
| Timer sound not playing | Tap anywhere on screen first — browsers require a user interaction before playing audio |
| File won't open on phone | Try a different browser — Chrome recommended |
| Can't find file on Android | Check Downloads folder in Files/My Files app |

---

*Built with ❤️ using HTML, CSS, JavaScript, and Claude AI.*
