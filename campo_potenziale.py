import numpy as np
import matplotlib.pyplot as plt

k_att = 1 #rigidita molla
d_sat = 2 #cono troncato
passo = 0.05 
tolleranza = 0.10
num_max_passi = 5000
eta = 1
rho0 = 1
finestra= 40
soglia_forza = 0.6
progresso_min = 0.10
passi_casuali = 100
margine = 0.15

matricola = 82500263
generatore = np.random.default_rng(matricola)

def forza_attrattiva(q, goal):
    differenza = q - goal
    distanza = np.linalg.norm(differenza) 

    if distanza <= d_sat:
        return -k_att * differenza

    return -k_att * d_sat * differenza / distanza

def forza_repulsiva(q, ostacoli):

    # 1. Inizializzazione della forza repulsiva
    forza_rep = np.zeros(2)

    # 2. Calcolo della repulsione per ogni ostacolo
    for ostacolo in ostacoli:

        rho,gradiente = distanza_cerchio(q, ostacolo[0], ostacolo[1])

        # 3. Calcolo della forza repulsiva
        if rho <= rho0:

            # Evita divisioni per zero
            if rho < 0.001:
                rho = 0.001

            modulo = eta * (1/rho - 1/rho0) / rho**2

            # Somma della forza repulsiva
            forza_rep += modulo * gradiente

    return forza_rep

def forza_repulsiva_pareti(q, pareti):

    # 1. Inizializzazione della forza repulsiva
    forza_rep = np.zeros(2)

    # 2. Calcolo della repulsione per ogni parete
    for parete in pareti:

        rho, gradiente = distanza_parete(q, parete)

        # 3. Calcolo della forza repulsiva
        if rho <= rho0:

            # Evita divisioni per zero
            if rho < 0.001:
                rho = 0.001

            modulo = eta * (1/rho - 1/rho0) / rho**2

            # Somma della forza repulsiva
            forza_rep += modulo * gradiente

    return forza_rep

def distanza_cerchio(q, centro, raggio):

    # 1. Calcolo della distanza dal centro
    differenza = q - centro
    distanza_centro = np.linalg.norm(differenza)

    # 2. Calcolo della distanza dalla superficie
    if distanza_centro < 1e-9:
        rho = -raggio #distanza del robot dalla superficie dell'ostacolo
        direzione = np.array([1.0, 0.0])

    else:
        rho = distanza_centro - raggio
        direzione = differenza / distanza_centro

    return rho, direzione

def genera_ostacoli(gen, start, goal):

    ostacoli = []

    # Generazione di 5 ostacoli
    while len(ostacoli) < 5:

        # Estrazione del centro casuale
        centro = gen.uniform(1.5, 8.5, size=2)

        # Raggio dell'ostacolo
        raggio = 0.6

        # Controllo distanza dallo start
        distanza_start = np.linalg.norm(centro - start)

        if distanza_start < raggio + 1:
            continue

        # Controllo distanza dal goal
        distanza_goal = np.linalg.norm(centro - goal)

        if distanza_goal < raggio + 1:
            continue

        # Controllo distanza dagli altri ostacoli
        for ostacolo in ostacoli:

            centro_altro = ostacolo[0]
            raggio_altro = ostacolo[1]

            distanza = np.linalg.norm(centro - centro_altro)

            if distanza < raggio + raggio_altro + 1:
                break

        else:
            # Aggiunta dell'ostacolo
            ostacoli.append((centro, raggio))

    return ostacoli

def lunghezza_percorso(traiettoria):

    lunghezza = 0

    # Calcolo della distanza tra punti consecutivi
    for i in range(1, len(traiettoria)):

        differenza = traiettoria[i] - traiettoria[i-1]
        distanza = np.linalg.norm(differenza)

        lunghezza += distanza

    return lunghezza 

def distanza_minima(traiettoria, ostacoli):

    minimo = float("inf")

    for q in traiettoria:

        for ostacolo in ostacoli:

            centro = ostacolo[0]
            raggio = ostacolo[1]

            rho, direzione = distanza_cerchio(q, centro, raggio)

            if rho < minimo:
                minimo = rho

    return minimo

def crea_parete(inizio, fine):
    # 1. Calcolo della lunghezza della parete
    lunghezza = np.linalg.norm(fine - inizio)

    # 2. Calcolo del numero di punti
    numero = round(lunghezza / 0.05) + 1

    # 3. Generazione dei punti lungo il segmento
    punti = np.linspace(inizio, fine, numero)

    return punti

def distanza_parete(q, punti):
    # 1. Calcolo delle distanze da tutti i punti della parete
    distanze = np.linalg.norm(q - punti, axis=1)

    # 2. Ricerca dell'indice del punto più vicino
    indice = np.argmin(distanze)

    # 3. Calcolo della distanza minima
    rho = distanze[indice]

    # 4. Calcolo della direzione
    if rho < 1e-9:
        direzione = np.array([1.0, 0.0])
    else:
        direzione = (q - punti[indice]) / rho

    return rho, direzione



def naviga(start, goal, ostacoli, pareti, rimedio, gen):

    # 1. Inizializzazione
    q = np.array(start, dtype=float)
    goal = np.array(goal, dtype=float)

    traiettoria = [q.copy()]
    contatore = 0
    recuperi = 0
    indici_casuali = []

    moduli_forza = []
    distanze_goal = []

    # 2. Ciclo di movimento
    while contatore < num_max_passi:

        distanza = np.linalg.norm(q - goal)

        # Controllo arrivo
        if distanza <= tolleranza:
            print("Goal raggiunto!")
            break

        # Calcolo della forza totale
        forza = (
            forza_attrattiva(q, goal)
            + forza_repulsiva(q, ostacoli)
            + forza_repulsiva_pareti(q, pareti)
        )

        modulo_forza = np.linalg.norm(forza)

        moduli_forza.append(modulo_forza)
        distanze_goal.append(distanza)

        # Controllo del blocco
        if len(moduli_forza) >= finestra:

            forza_media = np.mean(moduli_forza[-finestra:])
            progresso = distanze_goal[-finestra] - distanze_goal[-1]

            if (
                forza_media < soglia_forza
                and progresso < progresso_min
                and distanza > tolleranza
            ):

                print(
                    "Blocco riconosciuto al passo", contatore,
                    "| Forza media:", round(forza_media, 4),
                    "| Progresso:", round(progresso, 4)
                )

                # Se il rimedio è disattivato
                if not rimedio:
                    break

                # Passeggiata casuale
                recuperi += 1
                angolo = gen.uniform(0, 2 * np.pi)

                for _ in range(passi_casuali):

                    # Rispetta il numero massimo di passi
                    if contatore >= num_max_passi:
                        break

                    # Calcolo del nuovo punto
                    q_nuovo = q + passo * np.array([
                        np.cos(angolo),
                        np.sin(angolo)
                    ])

                    # Controllo dei limiti dell'ambiente
                    valido = (
                        0 <= q_nuovo[0] <= 10
                        and 0 <= q_nuovo[1] <= 10
                    )

                    # Controllo della distanza dalle pareti
                    for parete in pareti:

                        rho, _ = distanza_parete(q_nuovo, parete)

                        if rho < margine:
                            valido = False
                            break

                    # Controllo degli ostacoli circolari
                    for ostacolo in ostacoli:

                        rho, _ = distanza_cerchio(
                            q_nuovo, ostacolo[0], ostacolo[1]
                        )

                        if rho < margine:
                            valido = False
                            break

                    # Se il punto non è valido, cambio angolo
                    if not valido:
                        angolo = gen.uniform(0, 2 * np.pi)
                        continue

                    # Aggiornamento della posizione
                    q = q_nuovo

                    traiettoria.append(q.copy())
                    indici_casuali.append(len(traiettoria) - 1)
                    contatore += 1

                    # Controllo arrivo durante il recupero
                    if np.linalg.norm(q - goal) <= tolleranza:
                        break

                # Svuotamento delle liste
                moduli_forza.clear()
                distanze_goal.clear()

                continue

        # Controllo forza nulla
        if modulo_forza == 0:
            print("Forza nulla: impossibile proseguire.")
            break

        # Movimento normale
        direzione = forza / modulo_forza
        q = q + passo * direzione

        traiettoria.append(q.copy())
        contatore += 1

    else:
        print("Numero massimo di passi raggiunto.")

    print("Numero di passi:", contatore)
    print("Numero di recuperi:", recuperi)

    return traiettoria, recuperi, indici_casuali

# Posizione iniziale e goal
start = np.array([0.5, 0.5])
goal = np.array([9.5, 9.5])

# Generazione degli ostacoli
ostacoli = genera_ostacoli(generatore, start, goal)

# Avvio della navigazione
traiettoria, _, _ = naviga(start, goal, ostacoli, [], False, generatore)

numero_passi = len(traiettoria) - 1

lunghezza = lunghezza_percorso(traiettoria)

distanza_min = distanza_minima(traiettoria, ostacoli)

print("Lunghezza del percorso:", round(lunghezza,2), "m")
print("Distanza minima dagli ostacoli:", round(distanza_min,2), "m")

# Creazione della figura
fig, ax = plt.subplots()

traiettoria_array = np.array(traiettoria)

# Disegno della traiettoria
ax.plot(
    traiettoria_array[:, 0],
    traiettoria_array[:, 1],
    label="traiettoria"
)

# Disegno degli ostacoli e delle bolle
for ostacolo in ostacoli:

    centro = ostacolo[0]
    raggio = ostacolo[1]

    cerchio = plt.Circle(centro, raggio, color="gray")
    ax.add_patch(cerchio)

    bolla = plt.Circle(
        centro,
        raggio + rho0,
        fill=False,
        linestyle="--",
        color="gray"
    )
    ax.add_patch(bolla)

# Disegno della partenza
ax.plot(start[0], start[1], "o", label="partenza")

# Disegno del goal
ax.plot(goal[0], goal[1], "*", markersize=15, label="goal")

# Limiti degli assi
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)

# Proporzioni
ax.set_aspect("equal")

# Titolo con le tre misure
ax.set_title(
    f"Prova 1: ostacoli sparsi\n"
    f"Passi: {numero_passi} | "
    f"Lunghezza: {lunghezza:.2f} m | "
    f"Distanza minima: {distanza_min:.2f} m"
)

# Etichette
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")

# Legenda
ax.legend()

# Salvataggio
fig.savefig("prova1.png")

# Visualizzazione
plt.show()

# Prova 2: creazione delle tre pareti

# Braccio inferiore
parete1 = crea_parete(
    np.array([4.0, 4.2]),
    np.array([6.5, 4.2])
)

# Fondo
parete2 = crea_parete(
    np.array([6.5, 4.2]),
    np.array([6.5, 5.8])
)

# Braccio superiore
parete3 = crea_parete(
    np.array([6.5, 5.8]),
    np.array([4.0, 5.8])
)

# Inserimento delle pareti nella lista
pareti = [parete1, parete2, parete3]

# Posizione iniziale e goal
start2 = np.array([1.0, 5.0])
goal2 = np.array([9.0, 5.0])

# Avvio della navigazione
traiettoria2, _, _ = naviga(start2, goal2, [], pareti, False, generatore)

# Calcolo del numero di passi
numero_passi2 = len(traiettoria2) - 1

# Calcolo della lunghezza del percorso
lunghezza2 = lunghezza_percorso(traiettoria2)

# Stampa dei risultati
print("Lunghezza del percorso:", round(lunghezza2, 2), "m")

# Creazione della figura
fig, ax = plt.subplots()

# Conversione della traiettoria in array
traiettoria2_array = np.array(traiettoria2)

# Disegno della traiettoria
ax.plot(
    traiettoria2_array[:, 0],
    traiettoria2_array[:, 1],
    label="traiettoria"
)

# Disegno delle tre pareti
for parete in pareti:

    ax.plot(
        parete[:, 0],
        parete[:, 1],
        color="gray",
        linewidth=4
    )

# Disegno del punto di blocco
punto_blocco = traiettoria2[-1]

ax.plot(
    punto_blocco[0],
    punto_blocco[1],
    "x",
    color="black",
    markersize=12,
    label="blocco riconosciuto"
)

# Disegno della partenza
ax.plot(
    start2[0],
    start2[1],
    "o",
    label="partenza"
)

# Disegno del goal
ax.plot(
    goal2[0],
    goal2[1],
    "*",
    markersize=15,
    label="goal"
)

# Limiti degli assi
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)

# Proporzioni
ax.set_aspect("equal")

# Calcolo della distanza dal goal nel punto di blocco
distanza_blocco = np.linalg.norm(punto_blocco - goal2)

# Titolo con le misure
ax.set_title(
    f"Prova 2: trappola a U\n"
    f"Passi: {numero_passi2} | "
    f"Distanza dal goal: {distanza_blocco:.2f} m"
)

# Etichette
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")

# Legenda
ax.legend()

# Salvataggio
fig.savefig("prova2.png")

# Visualizzazione
plt.show()

# PROVA 3: PASSEGGIATA CASUALE
start3 = start2.copy()
goal3 = goal2.copy()

# Navigazione con rimedio attivato
traiettoria3, recuperi3, indici3 = naviga(
    start3, goal3, [], pareti, True, generatore
)

# Numero di passi
numero_passi3 = len(traiettoria3) - 1

# Lunghezza del percorso
lunghezza3 = lunghezza_percorso(traiettoria3)

# Distanza finale dal goal
distanza_finale3 = np.linalg.norm(
    traiettoria3[-1] - goal3
)

# Verifica del raggiungimento del goal
if distanza_finale3 <= tolleranza:
    print("Prova 3: Goal raggiunto!")
else:
    print("Prova 3: Goal non raggiunto.")

print("Numero di passi:", numero_passi3)
print("Numero di recuperi:", recuperi3)
print("Lunghezza del percorso:", round(lunghezza3, 2), "m")
print("Distanza finale dal goal:", round(distanza_finale3, 2), "m")

# Creazione della figura
fig, ax = plt.subplots()

# Conversione della traiettoria in array
traiettoria3_array = np.array(traiettoria3)

# Disegno della traiettoria normale
ax.plot(
    traiettoria3_array[:, 0],
    traiettoria3_array[:, 1],
    color="blue",
    label="traiettoria"
)

# Evidenziazione dei tratti casuali
for i, indice in enumerate(indici3):

    ax.plot(
        traiettoria3_array[indice-1:indice+1, 0],
        traiettoria3_array[indice-1:indice+1, 1],
        color="orange",
        linewidth=2,
        label="passeggiata casuale" if i == 0 else None
    )

# Disegno delle tre pareti
for parete in pareti:

    ax.plot(
        parete[:, 0],
        parete[:, 1],
        color="gray",
        linewidth=4
    )

# Disegno della partenza
ax.plot(
    start3[0], start3[1],
    "o",
    label="partenza"
)

# Disegno del goal
ax.plot(
    goal3[0], goal3[1],
    "*",
    markersize=15,
    label="goal"
)

# Limiti degli assi
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)

# Proporzioni
ax.set_aspect("equal")

# Titolo
ax.set_title(
    f"Prova 3: passeggiata casuale\n"
    f"Passi: {numero_passi3} | "
    f"Recuperi: {recuperi3} | "
    f"Distanza finale: {distanza_finale3:.2f} m"
)

# Etichette
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")

# Legenda
ax.legend()

# Salvataggio
fig.savefig("prova3.png")

# Visualizzazione
plt.show()