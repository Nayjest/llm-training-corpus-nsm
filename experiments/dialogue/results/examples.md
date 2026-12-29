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
> Der erste Zug braucht 68 Minuten und hält 7-mal. Der zweite braucht 167 Minuten und hält 11-mal.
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

### correct · 2

```text
> Julia hatte 50 Knöpfe und Kerstin hatte 12. Kerstin bekam 6 von Julia.
  Wie viele hat Kerstin jetzt?
< 18.
> Moment, ich frage nach Julia.
< 44.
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

### what_if · 4

```text
> Anfangs hatte Kerstin 5 Bleistifte, Daniel dagegen 19. Kerstin schenkte Daniel 2 davon.
  Wie viele sind es insgesamt?
< 24.
> Wie viele Bleistifte hat Kerstin nun?
< 3.
> Wie viele Bleistifte hat Daniel nun?
< 21.
> Was, wenn Daniel stattdessen Kerstin 2 gibt?
< 17.
```

### clarify · 2

```text
> Anfangs hatte Jan 15 Aufkleber, Lukas dagegen 35. Danach bekam Jan 2 von Lukas.
  Wie hoch ist die Gesamtzahl?
< 50.
> Wie viele bei ihm?
< Meinst du Jan oder Lukas?
> Wie viele hat Lukas jetzt?
< 33.
```

### time · 4

```text
> Renate hatte zuerst 9 Fahrkarten, Wolfgang dagegen 9. Renate gab Wolfgang 5 davon.
  Wie viele haben sie zusammen?
< 18.
> Auf wie viele kommt Wolfgang jetzt?
< 14.
> Und sie?
< 4.
> Wie viele waren es zuvor?
< 9.
```

### recall · 7

```text
> Anfangs hatte Claudia 39 Fahrkarten, Peter dagegen 27. Peter gab Claudia 9 davon.
  Wer bekam die 9?
< Claudia.
> Wer hat jetzt mehr?
< Claudia.
> Wie viele gab Peter ab?
< 9.
> Wie hoch ist die Gesamtzahl?
< 66.
> Wie viele hat Peter am Ende?
< 18.
> Wie viele hatte Claudia anfangs?
< 39.
> Was hast du zuerst gesagt?
< Claudia.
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

### switch · 2

```text
> Of the pencils, 19 belonged to Elizabeth and 25 to Laura. Elizabeth gave Laura 5.
  What did Elizabeth start with?
< 19.
> And how many for Laura?
< 25.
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
> How many times does the first train stop?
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

### what_if · 3

```text
> Alice had 10 apples and Paul had 28. Then Paul handed 4 over to Alice.
  How many did Alice end up with?
< 14.
> How many does Paul have now?
< 24.
> What if it was 3 instead?
< 25.
```

### clarify · 2

```text
> Of the coins, 10 belonged to Laura and 35 to Susan. Laura got 9 from Susan.
  How many coins did Laura have before the exchange?
< 10.
> No, you've misunderstood.
< What would you like to know?
> So what's the count for Laura?
< 19.
```

### time · 5

```text
> They counted their stickers. Natalie had 26, Grace had 7. Natalie gave 4 of them to Grace.
  How many did Grace get from Natalie?
< 4.
> Who ended up with more stickers?
< Natalie.
> How many stickers does Natalie have now?
< 22.
> How many stickers did Grace have before the exchange?
< 7.
> And now?
< 11.
```

### recall · 4

```text
> At first Megan had 11 pencils, while Linda had 11. Megan got 4 from Linda.
  What's the total?
< 22.
> How many did Linda give away?
< 4.
> How many pencils did Megan have before the exchange?
< 11.
> Go back to your second reply.
< 4.
```

## es

### continue · 3

```text
> Mantén el mismo salto: 78, 67, 56, 45.
  ¿Qué dos vienen ahora?
< 34, 23.
> Sigue otros dos pasos.
< 12, 1.
> tres más, por favor
< -10, -21, -32.
```

### switch · 2

```text
> Tren 1: 5 paradas en 79 minutos. Tren 2: 6 paradas en 157 minutos.
  ¿Cuántas paradas hace el segundo tren?
< 6.
> ¿Qué hay del primero?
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
> De las postales, 47 eran de Inés y 27 de Andrea. Luego Andrea le pasó 7 a Inés.
  ¿Quién tiene más ahora?
< Inés.
> ¿Quién las dio?
< Andrea.
> ¿Con cuántas se quedó Andrea al final?
< 20.
> No me refería a eso.
< ¿Qué quieres saber exactamente?
> No exactamente. Quería decir Inés.
< 54.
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
> Raquel tenía 28 monedas y Andrés tenía 47. Luego Andrés le pasó 22 a Raquel.
  ¿Cuántas tienen en total?
< 75.
> ¿Cuántas monedas tiene Raquel ahora?
< 50.
> ¿Y si intercambiaran los papeles?
< 6.
```

### clarify · 2

```text
> De las monedas, 25 eran de Laura y 35 de Carlos. Luego Carlos le pasó 6 a Laura.
  ¿Cuántas tenía Carlos al principio?
< 35.
> Otra pregunta distinta.
< ¿Qué quieres saber exactamente?
> Me refiero a Laura.
< 25.
```

### time · 3

```text
> De las manzanas, 38 eran de Alicia y 20 de Luis. Alicia le regaló 10 a Luis.
  ¿Con cuántas se quedó Luis al final?
< 30.
> ¿Con cuántas empezó Alicia?
< 38.
> ¿Con cuántas se queda?
< 28.
```

### recall · 7

```text
> Al principio, Daniel tenía 45 fichas y Álvaro, 50. Álvaro le regaló 15 a Daniel.
  ¿Quién recibió esas 15?
< Daniel.
> ¿Cuántas tienen en total?
< 95.
> ¿Quién las dio?
< Álvaro.
> ¿Cuántas recibió Daniel de Álvaro?
< 15.
> ¿Con cuántas se quedó Álvaro al final?
< 35.
> ¿Cuántas tiene ahora Daniel?
< 60.
> ¿Primera respuesta?
< Daniel.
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

### switch · 2

```text
> Train 1 : 8 arrêts en 178 minutes. Train 2 : 7 arrêts en 168 minutes.
  Combien de minutes met le premier train ?
< 178.
> Pour le deuxième ?
< 168.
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

### correct · 5

```text
> Benoît avait 37 cartes postales et Éric en avait 27. Benoît en a reçu 11 de la part de Éric.
  Qui a fait le don ?
< Éric.
> Quel est le total à deux ?
< 64.
> Et pour Éric, combien au départ ?
< 27.
> Je ne parle pas de ça.
< Que veux-tu savoir exactement ?
> Pardon, c’était Benoît.
< 37.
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
> Romain avait 17 pièces et Sophie en avait 10. Ensuite, Romain en a donné 9 à Sophie.
  Qui a reçu les 9 ?
< Sophie.
> Et pour Sophie, ça fait combien maintenant ?
< 19.
> Et si Sophie en avait donné 9 à Romain ?
< 1.
```

### clarify · 3

```text
> Au début, Émilie avait 15 crayons, contre 8 pour Claire. Puis Claire en a passé 6 à Émilie.
  Combien en tout ?
< 23.
> Quel est le total pour Claire à présent ?
< 2.
> Non, pas ça.
< Que veux-tu savoir exactement ?
> Je parle de Émilie.
< 21.
```

### time · 4

```text
> Voici le nombre de pièces au départ. Céline en avait 35 et Christophe en avait 16. Puis Céline en a passé 10 à Christophe.
  Qui en a reçu ?
< Christophe.
> Combien ont changé de mains ?
< 10.
> Et pour Christophe, combien au départ ?
< 16.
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
> Zachowaj ten sam krok: 290, 282, 274.
  Podaj dwa kolejne.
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
> Przy podziale pocztówek do Zofii trafiło 49, a do Magdaleny 19. Następnie Zofia dała Magdalenie 7.
  Ile zmieniło właściciela?
< 7.
> Jaka była początkowa liczba pocztówek u Zofii?
< 49.
> Policz też dla Magdaleny.
< 19.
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

### what_if · 4

```text
> Początkowy podział biletów: 16 dla Agaty, 45 dla Kamila. Następnie Kamil oddał Agacie 7.
  Ile tego jest w sumie?
< 61.
> Kto ma teraz więcej?
< Kamil.
> Ile biletów ma teraz Agata?
< 23.
> A gdyby nic nie zmieniło właściciela?
< 16.
```

### clarify · 2

```text
> Początkowy podział monet: 12 dla Agaty, 38 dla Weroniki. Agata podarowała Weronice 11.
  Ile mają razem?
< 50.
> A ona?
< Chodzi ci o Agatę czy o Weronikę?
> Chodzi mi o Agatę.
< 1.
```

### time · 4

```text
> Na początku do Stanisława należało 27 naklejek, a do Beaty 49. Potem Beata przekazała Stanisławowi 17.
  Kto coś oddał?
< Beata.
> Ile mają razem?
< 76.
> Ile naklejek ma teraz Beata?
< 32.
> A wcześniej?
< 49.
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
> Є два потяги. Перший у дорозі 178 хв, зупинок — 9. Другий їде 137 хв, зупинок — 12.
  Скільки зупинок у першого?
< 9.
> А що з другим?
< 12.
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
> Ось скільки в них було ґудзиків. В Уляни — 10, а в Миколи — 5. Потім Уляна дала Миколі 4.
  Хто отримав 4?
< Микола.
> То скільки в Миколи зараз?
< 9.
> А якщо не 4, а 3?
< 8.
```

### clarify · 2

```text
> В Оксани було 5 монет, а в Дарини — 36. Після цього Оксана віддала Дарині 4.
  А вдвох скільки мають?
< 41.
> А вона?
< Ти про Оксану чи про Дарину?
> А скільки зрештою стало в Оксани?
< 1.
```

### time · 4

```text
> Спочатку в Матвія було 37 ґудзиків, в Ярини — 50. Ярина подарувала Матвієві 7.
  Скільки перейшло від Ярини до Матвія?
< 7.
> Хто отримав 7?
< Матвій.
> А скільки зрештою стало в Ярини?
< 43.
> А якщо взяти початкову кількість?
< 50.
```

### recall · 6

```text
> Спочатку в Соломії було 28 наліпок, у Федора — 40. Федір подарував Соломії 18.
  Скільки перейшло від Федора до Соломії?
< 18.
> Хто тепер має більше?
< Соломія.
> А вдвох скільки мають?
< 68.
> Скільки тепер у Соломії?
< 46.
> Скільки було у Федора спочатку?
< 40.
> Повернись до другої відповіді.
< Соломія.
```
