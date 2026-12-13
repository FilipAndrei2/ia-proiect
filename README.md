# Simularea Conducerii Autonome a unui Autovehicul folosind Algoritmi Evolutivi

Proiect realizat in cadrul disciplinei Inteligenta Artificiala, care isi propune sa exploreze utilizarea algoritmilor evolutivi pentru dezvoltarea si optimizarea unor sisteme de conducere autonoma.

## Scopul proiectului

Scopul proiectului este de a implementa si testa algoritmi evolutivi in doua scenarii diferite de conducere autonoma. Prin intermediul acestora, vom urmari obtinerea unor comportamente cat mai eficiente ale autovehiculului, prin testarea si imbunatatirea succesiva a solutiilor generate.

## Functionalitatile autovehiculului

Autovehiculul din simulare va putea executa mai multe actiuni necesare deplasarii si realizarii manevrelor: viraje la stanga si la dreapta, accelerare, franare si mers inapoi.

De asemenea, intentionam sa adaugam si o functie de claxon, care ar putea fi folosita pentru avertizarea pietonilor, in cazul in care acestia vor fi inclusi in simulare. Implementarea acestei functii va depinde de complexitatea proiectului si de deciziile luate pe parcursul dezvoltarii.

## Scenarii de simulare

### 1. Parcare autonoma

In primul scenariu, vom implementa un algoritm evolutiv care sa invete autovehiculul sa parcheze singur intr-un mediu 2D.

Obiective:
- Minimizarea numarului de manevre necesare pentru realizarea parcarii.
- Evitarea coliziunilor cu obstacolele si cu alte autovehicule.
- Atingerea pozitiei finale de parcare cu o orientare corecta.
- Adaptarea manevrelor in functie de spatiul disponibil si de pozitia obstacolelor.

Exista si posibilitatea introducerii pietonilor in simulare, insa acest aspect va fi stabilit in functie de complexitatea implementarii.

### 2. Conducere autonoma pe un circuit de curse

Al doilea scenariu presupune implementarea unui algoritm evolutiv care sa permita autovehiculului sa parcurga autonom un circuit de curse, inspirat de cele utilizate in Formula 1.

Circuitul va contine mai multe tipuri de portiuni, precum drumuri drepte, curbe si intersectii, fiecare necesitand un comportament diferit din partea autovehiculului.

Obiective:
- Parcurgerea intregului circuit fara iesirea de pe pista.
- Mentinerea tuturor celor patru roti in interiorul limitelor traseului.
- Adaptarea directiei si a vitezei in functie de configuratia circuitului.
- Gestionarea curbelor de 90 si 180 de grade.
- Reglarea vitezei prin accelerare si franare, in functie de traseul urmat.
- Mentinerea unei traiectorii corecte in timpul virajelor.
- Navigarea prin intersectii de tip 3-way si 4-way si alegerea directiei corespunzatoare.
- Minimizarea timpului necesar pentru parcurgerea circuitului.
- Imbunatatirea continua a stilului de conducere pentru obtinerea unor rezultate cat mai bune.

## Tehnologii utilizate

- **Python** – limbajul de programare folosit pentru implementarea logicii aplicatiei si a algoritmilor evolutivi.
- **Pygame** – biblioteca folosita pentru realizarea mediului grafic 2D si simularea deplasarii autovehiculului.

## Mediul de simulare

Ambele scenarii vor fi realizate intr-un mediu 2D, cu perspectiva top-down (vedere de sus). Acesta va permite vizualizarea autovehiculului, a obstacolelor si a traseelor pe care acesta trebuie sa le parcurga.

Mediul de simulare va fi folosit pentru testarea solutiilor generate de algoritmii evolutivi, compararea rezultatelor si imbunatatirea comportamentului autovehiculului de la o generatie la alta.

## Instalare si rulare

Clonarea repository-ului:

```bash
git clone https://github.com/FilipAndrei2/ia-proiect.git
cd ia-proiect
```

Instalarea dependintelor:

```bash
pip install -r requirements.txt
```

Pornirea aplicatiei:

```bash
python main.py
```
