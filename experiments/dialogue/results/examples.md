# First delivered example per language and move

The number in each heading is the user turn under test, starting at one.
User turns begin with > and assistant replies with <.

## de

### continue · 5

```text
> Hier ist eine arithmetische Folge: 136, 133, 130.
  Welche zwei folgen?
< 127, 124.
> Und die nächsten zwei?
< 121, 118.
> Und dann?
< 115.
> Geh noch zwei Schritte weiter.
< 112, 109.
> zwei weitere
< 106, 103.
```

### switch · 3

```text
> Der erste Zug braucht 68 Minuten und hält 7 Mal. Der zweite braucht 167 Minuten und hält 11 Mal.
  Wie viele Halte hat der zweite?
< 11.
> Wie viele Minuten braucht der erste Zug?
< 68.
> Und der zweite Zug?
< 167.
```

### reverse · 4

```text
> Lies von links nach rechts: Pfirsich, Meer, See, Insel, Tasse, Weg, Aprikose, Wolf.
  Wie beginnt die Liste?
< Pfirsich.
> Noch ein Wort bitte.
< Meer.
> Und die nächsten beiden?
< See, Insel.
> Lies die Antwort in umgekehrter Reihenfolge vor.
< Insel, See.
```

### more · 4

```text
> Hier sind alle Haltestellen der Reihe nach: Bibliothek, Flughafen, Markt, Krankenhaus, Museum, Hafen, Post.
  Fang mit den ersten drei Haltestellen an.
< Bibliothek, Flughafen, Markt.
> Nenne die nächsten beiden Haltestellen.
< Krankenhaus, Museum.
> Noch eine.
< Hafen.
> Und dann?
< Post.
```

### correct · 4

```text
> Wer hat jetzt mehr?
  Dieter hatte zuerst 8 Aufkleber, Laura dagegen 10. Laura gab Dieter 7 davon.
< Dieter.
> Wie viele haben sie zusammen?
< 18.
> Wie viele hatte Dieter anfangs?
< 8.
> Ach nein. Wie viele bei Laura?
< 10.
```

### translate · 4

```text
> Hier sind alle Haltestellen der Reihe nach: Hotel, Post, Bahnhof, Bibliothek, Museum, Strand, Schule.
  Wie heißt die erste Haltestelle?
< Hotel.
> Was ist die nächste Haltestelle?
< Post.
> Wo beginnt und wo endet die Strecke?
< Erste Haltestelle: Hotel. Letzte Haltestelle: Schule.
> Versuch es auch auf Spanisch.
< Primera parada: hotel. Última parada: escuela.
```

### what_if · 3

```text
> Kerstin hatte zuerst 19 Fahrkarten, Daniel dagegen 46. Daniel schenkte Kerstin 3 davon.
  Wie viele hat Kerstin am Ende?
< 22.
> Nein, es geht um Daniel.
< 43.
> Was, wenn Daniel stattdessen 19 abgibt?
< 27.
```

### clarify · 2

```text
> Sie zählten ihre Fahrkarten. Jan hatte 29, Lukas hatte 39. Lukas gab Jan 13 davon.
  Wie hoch ist die Gesamtzahl?
< 68.
> Wie viele bei ihm?
< Meinst du Jan oder Lukas?
> Wie viele hat Lukas jetzt?
< 26.
```

### time · 4

```text
> Wie viele haben sie zusammen?
  Andreas hatte zuerst 35 Fahrkarten, Renate dagegen 37. Andreas gab Renate 33 davon.
< 72.
> Auf wie viele kommt Renate jetzt?
< 70.
> Und er?
< 2.
> Wie viele waren es zuvor?
< 35.
```

### recall · 6

```text
> Anfangs hatte Sebastian 7 Postkarten, Stefanie dagegen 39. Dann gab Sebastian 6 an Stefanie ab.
  Wie viele gab Sebastian ab?
< 6.
> Wie hoch ist die Gesamtzahl?
< 46.
> Wer hat etwas abgegeben?
< Sebastian.
> Wer hat jetzt mehr?
< Stefanie.
> Auf wie viele kommt Sebastian jetzt?
< 1.
> Zurück zur zweiten Antwort.
< 46.
```

## en

### continue · 3

```text
> This sequence goes up or down by a fixed amount: 268, 255, 242, 229.
  What are the next two?
< 216, 203.
> One more.
< 190.
> Can you carry on for three more?
< 177, 164, 151.
```

### switch · 4

```text
> Claire had 47 postcards and Samuel had 45. Then Samuel handed 20 over to Claire.
  What's the total?
< 92.
> Who got the 20?
< Claire.
> How many postcards does Samuel have now?
< 25.
> And her?
< 67.
```

### reverse · 4

```text
> I wrote these down in this order: bridge, rain, rabbit, table, cherry, cow, peach, forest, sea.
  Give me the first two.
< Bridge, rain.
> Another two, no repeats.
< Rabbit, table.
> Go on, two more words.
< Cherry, cow.
> Reverse that.
< Cow, cherry.
```

### more · 4

```text
> Here's my list: moon, bridge, road, lake, plum, bag, chair, rabbit, sky, apple, river, sun.
  Start with the first two.
< Moon, bridge.
> Another three, no repeats.
< Road, lake, plum.
> Next on the list?
< Bag.
> And the next two?
< Chair, rabbit.
```

### correct · 3

```text
> Train 1: 7 stops in 105 minutes. Train 2: 12 stops in 138 minutes.
  How many minutes does the second one take?
< 138.
> How often does the first one stop?
< 7.
> No, the second one.
< 12.
```

### translate · 2

```text
> Which four come first?
  I wrote these down in this order: lemon, cow, spoon, island, sun, mountain, bridge, snow, book, rabbit.
< Lemon, cow, spoon, island.
> Give me that answer in German.
< Zitrone, Kuh, Löffel, Insel.
```

### what_if · 4

```text
> At first Paul had 12 tickets, while Charlotte had 12. Charlotte gave 10 of them to Paul.
  Who was on the receiving end?
< Paul.
> How many does Charlotte have now?
< 2.
> How many tickets does Paul have now?
< 22.
> What if they swapped roles?
< 2.
```

### clarify · 2

```text
> Steven had 47 stickers and Joseph had 29. After that, Joseph received 10 from Steven.
  What's the total?
< 76.
> And him?
< Do you mean Steven or Joseph?
> How many does Steven have now?
< 37.
```

### time · 5

```text
> They counted their stickers. Lucy had 9, Benjamin had 5. Lucy gave 3 of them to Benjamin.
  How many did Benjamin get from Lucy?
< 3.
> Who ended up with more stickers?
< Benjamin.
> How many stickers does Lucy have now?
< 6.
> How many stickers did Benjamin have before the exchange?
< 5.
> And now?
< 8.
```

### recall · 6

```text
> Who got the 12?
  They counted their tickets. Amelia had 28, William had 16. Then Amelia handed 12 over to William.
< William.
> Who gave some away?
< Amelia.
> How many changed hands?
< 12.
> How many tickets does William have now?
< 28.
> I meant to ask about Amelia.
< 16.
> What was the very first thing you said?
< William.
```

## es

### continue · 5

```text
> Es una progresión aritmética: 62, 58, 54.
  Avanza tres pasos.
< 50, 46, 42.
> Avanza dos pasos más.
< 38, 34.
> ¿Y después?
< 30.
> Tres más.
< 26, 22, 18.
> dos más, por favor
< 14, 10.
```

### switch · 2

```text
> Contaron las entradas. Patricia tenía 19 y Manuel tenía 28. Después Manuel recibió 14 de Patricia.
  ¿Con cuántas se quedó Manuel al final?
< 42.
> ¿Qué hay de ella?
< 5.
```

### reverse · 4

```text
> Anoté las palabras en este orden: ciruela, melocotón, gato, albaricoque, nieve, reloj, isla, cielo, camino, plátano.
  ¿Cuáles son las tres primeras?
< Ciruela, melocotón, gato.
> ¿Otra?
< Albaricoque.
> ¿La siguiente pareja?
< Nieve, reloj.
> Ahora al contrario.
< Reloj, nieve.
```

### more · 2

```text
> Estas son todas las paradas del recorrido: puerto, hotel, fábrica, centro, aeropuerto, parque, museo, escuela.
  Empieza por las tres primeras paradas.
< Puerto, hotel, fábrica.
> Otras tres.
< Centro, aeropuerto, parque.
```

### correct · 5

```text
> De las postales, 12 eran de Diego y 9 de Paula. Luego Paula le pasó 3 a Diego.
  ¿Quién tiene más ahora?
< Diego.
> ¿Quién las dio?
< Paula.
> ¿Con cuántas se quedó Paula al final?
< 6.
> No me refería a eso.
< ¿Qué quieres saber exactamente?
> No exactamente. Quería decir Diego.
< 15.
```

### translate · 2

```text
> Por orden: plátano, libro, isla, mesa, manzana, gato, reloj.
  Lee las tres primeras palabras.
< Plátano, libro, isla.
> ¿Puedes decirlo en inglés?
< Banana, book, island.
```

### what_if · 3

```text
> De las fichas, 10 eran de José y 5 de Marta. Marta le regaló 3 a José.
  ¿Con cuántas se quedó José al final?
< 13.
> No exactamente. Quería decir Marta.
< 2.
> ¿Y si intercambiaran los papeles?
< 8.
```

### clarify · 4

```text
> Al principio, María tenía 9 postales y José, 28. Luego José le pasó 5 a María.
  ¿Quién recibió esas 5?
< María.
> ¿Cuántas hay en conjunto?
< 37.
> ¿Cuántas postales tenía María antes?
< 9.
> No, así no.
< ¿Qué quieres saber exactamente?
> Al final, ¿cuántas tiene María?
< 14.
```

### time · 5

```text
> De las pegatinas, 20 eran de Andrés y 49 de Alicia. Andrés le dio 3 a Alicia.
  ¿Quién las recibió?
< Alicia.
> ¿Cuántas dio Andrés?
< 3.
> ¿Cuántas tiene ahora Alicia?
< 52.
> ¿Cuántas tenía Andrés al principio?
< 20.
> ¿Cuántas al final?
< 17.
```

### recall · 7

```text
> ¿Quién recibió esas 12?
  Al principio, Antonio tenía 28 fichas y Elena, 13. Elena le regaló 12 a Antonio.
< Antonio.
> ¿Cuántas tienen en total?
< 41.
> ¿Quién las dio?
< Elena.
> ¿Cuántas recibió Antonio de Elena?
< 12.
> ¿Con cuántas se quedó Elena al final?
< 1.
> ¿Cuántas tiene ahora Antonio?
< 40.
> ¿Primera respuesta?
< Antonio.
```

## fr

### continue · 5

```text
> Disons que nous sommes jeudi.
  Quel jour vient après ?
< Vendredi.
> Un de plus.
< Samedi.
> Encore un pas.
< Dimanche.
> Continue sur deux termes.
< Lundi, mardi.
> Encore trois pas.
< Mercredi, jeudi, vendredi.
```

### switch · 3

```text
> Denis avait 10 crayons et Florence en avait 5. Ensuite, Denis en a donné 3 à Florence.
  Qui a reçu les 3 ?
< Florence.
> Et pour Denis, combien au départ ?
< 10.
> Combien pour elle ?
< 5.
```

### reverse · 2

```text
> Quels sont le premier et le dernier arrêt ?
  Le bus dessert ces arrêts dans l’ordre : port, marché, école, aéroport, parc, bibliothèque.
< Premier arrêt : port. Dernier arrêt : bibliothèque.
> Et dans l’autre sens ?
< Premier arrêt : bibliothèque. Dernier arrêt : port.
```

### more · 2

```text
> Voici ma liste : mer, sac, chemin, vache, table, lac, lune, vent, nuage, renard, cerise.
  Quel est le premier mot ?
< Mer.
> Quels sont les trois suivants ?
< Sac, chemin, vache.
```

### correct · 2

```text
> Au départ, Chloé avait 9 boutons et Olivier, 11. Ensuite, Chloé en a donné 6 à Olivier.
  Combien en avait Olivier au début ?
< 11.
> Pardon, Chloé.
< 9.
```

### translate · 3

```text
> Donne les deux premiers mots.
  Dans l’ordre : île, poire, pêche, mer, chèvre, pont, chaise, vache, lapin, prune.
< Île, poire.
> Continue avec trois mots de plus.
< Pêche, mer, chèvre.
> En allemand
< Pfirsich, Meer, Ziege.
```

### what_if · 3

```text
> Romain avait 10 pièces et Sophie en avait 27. Ensuite, Romain en a donné 9 à Sophie.
  Qui a reçu les 9 ?
< Sophie.
> Et pour Sophie, ça fait combien maintenant ?
< 36.
> Et si on inversait les rôles ?
< 18.
```

### clarify · 2

```text
> Au début, Élodie avait 47 billets, contre 20 pour Émilie. Émilie en a offert 11 à Élodie.
  Quel est le total à deux ?
< 67.
> Et pour elle ?
< Tu veux dire Élodie ou Émilie ?
> Quel est le total pour Émilie à présent ?
< 9.
```

### time · 4

```text
> Voici le nombre de pièces au départ. Claire en avait 37 et Philippe en avait 14. Puis Claire en a passé 12 à Philippe.
  Qui en a reçu ?
< Philippe.
> Combien ont changé de mains ?
< 12.
> Et pour Philippe, combien au départ ?
< 14.
> Et maintenant ?
< 26.
```

### recall · 5

```text
> Dans l’ordre : forêt, soleil, citron, livre, étoile, pont, cheval, sac, clé, tasse.
  Lis les trois premiers mots.
< Forêt, soleil, citron.
> Et les deux suivants ?
< Livre, étoile.
> Trois de plus sans te répéter.
< Pont, cheval, sac.
> La paire suivante ?
< Clé, tasse.
> Reviens à ta deuxième réponse.
< Livre, étoile.
```

## pl

### continue · 5

```text
> Podaj dwa kolejne.
  Zachowaj ten sam krok: 290, 282, 274.
< 266, 258.
> A potem?
< 250.
> Podaj kolejne trzy.
< 242, 234, 226.
> Następny element?
< 218.
> A potem?
< 210.
```

### switch · 3

```text
> Oto początkowa liczba monet: Jadwiga ma 8, a Wojciech 7. Potem Jadwiga przekazała Wojciechowi 5.
  Ile zmieniło właściciela?
< 5.
> Z jaką liczbą zaczyna Jadwiga?
< 8.
> A ile w takim razie ma Wojciech?
< 7.
```

### reverse · 4

```text
> Oto moja lista: droga, rzeka, jezioro, góra, morze, las, most.
  Jakie dwa są na początku?
< Droga, rzeka.
> A jakie trzy są dalej na liście?
< Jezioro, góra, morze.
> A kolejne dwa?
< Las, most.
> Zacznij od ostatniego.
< Most, las.
```

### more · 3

```text
> Słowa są w takiej kolejności: śnieg, niebo, krzesło, morela, łyżka, śliwka, jabłko, księżyc, królik, gruszka, gwiazda.
  Od czego zaczyna się lista?
< Śnieg.
> Daj jeszcze trzy słowa.
< Niebo, krzesło, morela.
> Daj jeszcze trzy słowa.
< Łyżka, śliwka, jabłko.
```

### correct · 2

```text
> Pierwszy pociąg jedzie 146 minut i ma 11 przystanków, drugi jedzie 178 minut i ma 9 przystanków.
  Ile minut trwa podróż drugim?
< 178.
> Chodzi mi o pierwszy pociąg.
< 146.
```

### translate · 2

```text
> Tramwaj jedzie taką trasą: poczta, park, hotel, plaża, teatr, muzeum, szpital, biblioteka, fabryka.
  Gdzie trasa się zaczyna i gdzie się kończy?
< Pierwszy przystanek to poczta, a ostatni to fabryka.
> Jak to będzie po hiszpańsku?
< Primera parada: oficina de correos. Última parada: fábrica.
```

### what_if · 3

```text
> Na początku do Agaty należało 45 pocztówek, a do Kamila 17. Agata dała Kamilowi 6.
  Kto dostaje 6?
< Kamil.
> Ile ma teraz Agata?
< 39.
> A gdyby było odwrotnie?
< 51.
```

### clarify · 2

```text
> Ile kto ma pocztówek? Agata ma 12, a Weronika ma 10. Następnie Agata oddała Weronice 2.
  Ile mają razem?
< 22.
> A u niej?
< Chodzi ci o Agatę czy o Weronikę?
> Ile pocztówek ma teraz Agata?
< 10.
```

### time · 4

```text
> Przy podziale gruszek do Małgorzaty trafiło 5, a do Stanisława 12. Następnie Stanisław oddał Małgorzacie 3.
  Jaka jest łączna liczba gruszek?
< 17.
> Ile ma teraz Małgorzata?
< 8.
> Ile gruszek ma teraz Stanisław?
< 9.
> A wcześniej?
< 12.
```

### recall · 5

```text
> Słowa są w takiej kolejności: most, krowa, książka, kot, niebo, królik, słońce.
  Zacznij od trzech słów po kolei.
< Most, krowa, książka.
> Dwa więcej, bez powtórzeń.
< Kot, niebo.
> A następne?
< Królik.
> Jakie słowo jest dalej?
< Słońce.
> Powtórz drugą odpowiedź.
< Kot, niebo.
```

## uk

### continue · 3

```text
> Різниця між сусідніми числами стала: 48, 51, 54, 57.
  Що наступне?
< 60.
> Ще крок.
< 63.
> Що потім?
< 66.
```

### switch · 2

```text
> У Катерини було 13 груш, а у Василя — 11. Василь подарував Катерині 9.
  Скільки в них разом?
< 24.
> У нього скільки?
< 2.
```

### reverse · 2

```text
> Автобус зупиняється тут: стадіон, музей, пошта, центр, порт, готель, лікарня, вокзал, парк.
  Де починається і де закінчується маршрут?
< Перша зупинка — стадіон, остання — парк.
> А якщо їхати назад тим самим шляхом?
< Перша зупинка — парк, остання — стадіон.
```

### more · 4

```text
> Ось усі зупинки за маршрутом: театр, завод, ринок, бібліотека, парк, готель, стадіон.
  Назви перші дві зупинки.
< Театр, завод.
> Далі ще три.
< Ринок, бібліотека, парк.
> Яка наступна зупинка?
< Готель.
> Ще одну.
< Стадіон.
```

### correct · 2

```text
> Потяг №1: 11 зупинок за 149 хв. Потяг №2: 5 зупинок за 137 хв.
  Скільки зупинок робить перший потяг?
< 11.
> Ні, я про другий потяг.
< 5.
```

### translate · 5

```text
> Трамвай іде за таким маршрутом: стадіон, завод, вокзал, порт, ринок, лікарня.
  З якої зупинки почнемо?
< Стадіон.
> Ще дві.
< Завод, вокзал.
> Назви початкову й кінцеву зупинки.
< Перша зупинка — стадіон, остання — лікарня.
> А у зворотному напрямку?
< Перша зупинка — лікарня, остання — стадіон.
> Як перекласти твою відповідь? Треба англійською.
< The first stop is the hospital and the last is the stadium.
```

### what_if · 3

```text
> Ось скільки в них було ґудзиків. В Уляни — 5, а в Миколи — 30. Потім Уляна дала Миколі 4.
  Хто отримує 4?
< Микола.
> То скільки в Миколи зараз?
< 34.
> А якщо не 4, а 3?
< 33.
```

### clarify · 2

```text
> А вдвох скільки мають?
  В Оксани було 14 монет, а в Дарини — 5. Після цього Оксана віддала Дарині 4.
< 19.
> А в неї?
< Ти про Оксану чи про Дарину?
> Скільки монет тепер в Оксани?
< 10.
```

### time · 3

```text
> Удвох вони порахували, скільки в кого квитків. У Лесі було 30, у Матвія — 38. Згодом Матвій передав Лесі 11.
  То скільки в Лесі зараз?
< 41.
> Скільки тепер у Матвія?
< 27.
> А якщо взяти початкову кількість?
< 38.
```

### recall · 5

```text
> Слова записано в такій послідовності: міст, сонце, сумка, собака, хмара, абрикос, небо, місяць, годинник.
  Які два слова на початку?
< Міст, сонце.
> Назви наступні два слова.
< Сумка, собака.
> Що далі в списку?
< Хмара.
> Яке слово далі?
< Абрикос.
> Перша відповідь?
< Міст, сонце.
```
