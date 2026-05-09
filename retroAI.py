import os
import time
import pickle
from datetime import datetime
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import SerperDevTool, WebsiteSearchTool
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

# Carica le variabili dal file .env
load_dotenv()

# Recupera le chiavi
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

SECONDS_IN_1_HOURS = 3 * 60 * 60
ID_BLOG = '2811182295660485546'
SCOPES = ['https://www.googleapis.com/auth/blogger']

# --- FUNZIONI DI SUPPORTO ---

def leggi_pubblicati():
    if not os.path.exists("pubblicati.txt"):
        return []
    with open("pubblicati.txt", "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]

def aggiungi_pubblicato(titolo):
    with open("pubblicati.txt", "a", encoding="utf-8") as f:
        f.write(f"{titolo}\n")

def autenticazione():
    creds = None
    if os.path.exists('token.pickle'):
        with open('token.pickle', 'rb') as token:
            creds = pickle.load(token)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.pickle', 'wb') as token:
            pickle.dump(creds, token)
    return creds

def pubblica_post(blog_id, titolo, contenuto):
    creds = autenticazione()
    service = build('blogger', 'v3', credentials=creds)
    corpo_post = {
        "kind": "blogger#post",
        "title": titolo,
        "content": contenuto
    }
    invio = service.posts().insert(blogId=blog_id, body=corpo_post).execute()
    print(f"Post pubblicato! Link: {invio['url']}")
    aggiungi_pubblicato(titolo)

# --- LOOP PRINCIPALE ---

while True:
    current_date = datetime.now().strftime("%B %Y")
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
    os.environ["SERPER_API_KEY"] = SERPER_API_KEY

    openai_llm = LLM(model="gpt-4o-mini", temperature=0.4)
    search_tool = SerperDevTool()
    website_tool = WebsiteSearchTool()

    articoli_precedenti = leggi_pubblicati()
    nuovo_topic = False
    final_title = ""
    is_fallback_mode = False
    tentativo = 1

    # =========================================================
    # FASE 1: RICERCA E VERIFICA UNICITÀ (LOOP DI CONTROLLO)
    # =========================================================
    while not nuovo_topic:
        print(f"Tentativo {tentativo}: Verifica unicità argomento...")
        
        # Agente "Scout" usato temporaneamente per validare l'idea
        scout_validatore = Agent(
            role="Trend Researcher",
            goal="Individuare un tema unico per un articolo di retro-gaming.",
            backstory="Esperto di contenuti che sa distinguere se un tema è già stato trattato.",
            llm=openai_llm,
            allow_delegation=False
        )

        if tentativo <= 3:
            desc_task = f"""Trova una news recente sul retro-gaming (Oggi: {current_date}). 
            Articoli già pubblicati: {articoli_precedenti}.
            Se l'argomento è già presente (anche con parole diverse), scrivi 'DUPLICATO'. 
            Altrimenti scrivi SOLO il titolo scelto (max 60 car)."""
        else:
            is_fallback_mode = True
            desc_task = f"""Scegli un gioco famosissimo del passato (70-2000) NON presente qui: {articoli_precedenti}. 
            Se il gioco è già in lista, scrivi 'DUPLICATO'. Altrimenti scrivi SOLO il titolo (max 60 car)."""

        task_verifica = Task(
            description=desc_task,
            expected_output="Titolo o 'DUPLICATO'.",
            agent=scout_validatore
        )
        
        verifica_crew = Crew(agents=[scout_validatore], tasks=[task_verifica], verbose=False)
        risposta = verifica_crew.kickoff().raw.strip()

        if "DUPLICATO" not in risposta.upper() and risposta != "":
            final_title = risposta
            nuovo_topic = True
        else:
            tentativo += 1

    # =========================================================
    # FASE 2: DEFINIZIONE DEI 5 AGENTI (Tutti presenti)
    # =========================================================

    trend_scout_agent = Agent(
        role="AI Trend Scout",
        goal=f"Identificare i dettagli chiave per l'articolo: {final_title}",
        backstory=f"Appassionato di retro-gaming. Oggi è il {current_date}. Comunichi solo in italiano.",
        tools=[search_tool],
        verbose=True,
        llm=openai_llm,
        allow_delegation=False 
    )

    research_agent = Agent(
        role="Senior Research Analyst",
        goal="Trovare informazioni accurate sull'argomento scelto",
        backstory="Esperto in aneddoti di sviluppo, tecnica e storia della distribuzione.",
        tools=[search_tool, website_tool],
        verbose=True,
        llm=openai_llm,
        allow_delegation=False
    )

    outline_agent = Agent(
        role="Content Strategist",
        goal="Creare una struttura perfetta per l'articolo",
        backstory="Esperto SEO. Crei outline per massimizzare la leggibilità.",
        verbose=True,
        llm=openai_llm,
        allow_delegation=False
    )

    writer_agent = Agent(
        role="Senior Copywriter",
        goal="Scrivere articoli coinvolgenti in Markdown",
        backstory="Copywriter editoriale esperto. SCRIVI ESCLUSIVAMENTE IN ITALIANO.",
        verbose=True,
        llm=openai_llm,
        allow_delegation=False
    )

    html_formatter_agent = Agent(
        role="Technical Content Webmaster",
        goal="Convertire l'articolo in HTML pulito",
        backstory="Esperto di web publishing. Genera HTML puro senza blocchi markdown.",
        verbose=True,
        llm=openai_llm,
        allow_delegation=False
    )

    # =========================================================
    # FASE 3: DEFINIZIONE TASK
    # =========================================================

    topic_task = Task(
        description=f"Conferma e raffina il titolo: {final_title}. Deve essere in italiano, max 60 car.",
        expected_output="Titolo definitivo.",
        agent=trend_scout_agent
    )

    if is_fallback_mode:
        ricerca_prompt = f"Ricerca storica su {final_title}: focus su implementazione tecnica, distribuzione e accoglienza."
    else:
        ricerca_prompt = f"Ricerca approfondita sulla news: {final_title}. Trova dati e fonti."

    research_task = Task(
        description=ricerca_prompt,
        expected_output="Report dettagliato.",
        agent=research_agent,
        context=[topic_task]
    )

    outline_task = Task(
        description="Crea un outline SEO basato sulla ricerca.",
        expected_output="Struttura H2, H3.",
        agent=outline_agent,
        context=[research_task]
    )

    writing_task = Task(
        description="Scrivi l'articolo (<500 parole) in Markdown e in ITALIANO.",
        expected_output="Articolo Markdown.",
        agent=writer_agent,
        context=[outline_task, research_task]
    )

    html_task = Task(
        description="Converti in HTML (SOLO corpo da <h2> in poi). Niente tag <html> o <body>.",
        expected_output="HTML puro.",
        agent=html_formatter_agent,
        context=[writing_task]
    )

    # =========================================================
    # FASE 4: ESECUZIONE E PUBBLICAZIONE
    # =========================================================

    crew = Crew(
        agents=[trend_scout_agent, research_agent, outline_agent, writer_agent, html_formatter_agent],
        tasks=[topic_task, research_task, outline_task, writing_task, html_task],
        process=Process.sequential,
        verbose=True
    )

    crew.kickoff()

    testo_html = html_task.output.raw
    titolo_finale = topic_task.output.raw

    try:
        pubblica_post(ID_BLOG, titolo_finale, testo_html)
        print(f"OK: Pubblicato '{titolo_finale}'")
    except Exception as e:
        print(f"Errore: {e}")

    time.sleep(SECONDS_IN_1_HOURS)