# Error analysis: `full_ft` vs. `lora_r16` (seed 17)

## `full_ft`: most frequent confusions

- Business -> Sci/Tech: 153
- Sci/Tech -> Business: 69
- World -> Business: 43
- World -> Sci/Tech: 35
- Business -> World: 32

### `full_ft`: highest-confidence errors

- conf 0.999, true **Business**, predicted **Sports**: Special to ESPN.com It #39;s the age old question: quot;What do you give to the man who #39;s been everything? quot;. Only time will tell whether Phil Knight #39;s retirement will be as long-lived as so many players he …
- conf 0.999, true **World**, predicted **Sports**: Ljubicic Downs Hanescu at Open De Moselle Top-seeded Ivan Ljubicic of Croatia beat Victor Hanescu of Romania 6-4, 6-4 Tuesday in the first round of the Open de Moselle.
- conf 0.999, true **Sci/Tech**, predicted **World**: Bush Scraps Most U.S. Sanctions on Libya (Reuters) Reuters - President Bush on Monday formally\ended the U.S. trade embargo on Libya to reward it for giving\up weapons of mass destruction but left in place U.S.\terroris…
- conf 0.999, true **Sci/Tech**, predicted **Sports**: Bryant Makes First Appearance at Trial (AP) AP - NBA star Kobe Bryant arrived at his sexual assault trial Monday as attorneys in the case who spent the weekend poring over questionnaires prepared to question potential j…
- conf 0.999, true **Sci/Tech**, predicted **World**: Philippines mourns dead in Russian school siege The Philippines Saturday expressed quot;deepest sympathy quot; to the families of the dead in the Russian school siege on Friday, in which 322 people were killed when Russ…
- conf 0.999, true **Business**, predicted **World**: World briefs LONDON - A man wielding a machete and a knife attacked two security guards at the building housing the headquarters of the British domestic intelligence service MI5 on Friday, police said.
- conf 0.999, true **Business**, predicted **Sports**: Brewers buyer expected to step out of the shadows Monday MILWAUKEE - Paul Attanasio says the story of his brother buying a baseball team is like a script straight out of Hollywood. He should know.
- conf 0.999, true **World**, predicted **Business**: Oil prices bubble to record high The price of oil has continued its sharp rise overnight, closing at a record high. The main contract in New York, light sweet crude for delivery next month, has closed at a record \$US46…

## `lora_r16`: most frequent confusions

- Business -> Sci/Tech: 196
- Sci/Tech -> Business: 61
- World -> Business: 48
- World -> Sci/Tech: 44
- Business -> World: 42

### `lora_r16`: highest-confidence errors

- conf 0.999, true **Business**, predicted **Sports**: Special to ESPN.com It #39;s the age old question: quot;What do you give to the man who #39;s been everything? quot;. Only time will tell whether Phil Knight #39;s retirement will be as long-lived as so many players he …
- conf 0.999, true **Sci/Tech**, predicted **Sports**: Bryant Makes First Appearance at Trial (AP) AP - NBA star Kobe Bryant arrived at his sexual assault trial Monday as attorneys in the case who spent the weekend poring over questionnaires prepared to question potential j…
- conf 0.999, true **Sci/Tech**, predicted **World**: Philippines mourns dead in Russian school siege The Philippines Saturday expressed quot;deepest sympathy quot; to the families of the dead in the Russian school siege on Friday, in which 322 people were killed when Russ…
- conf 0.999, true **World**, predicted **Sports**: Ljubicic Downs Hanescu at Open De Moselle Top-seeded Ivan Ljubicic of Croatia beat Victor Hanescu of Romania 6-4, 6-4 Tuesday in the first round of the Open de Moselle.
- conf 0.999, true **Sports**, predicted **World**: French Take Gold, Bronze in Single Kayak ATHENS, Greece - Winning on whitewater runs in the family for Frenchman Benoit Peschier, though an Olympic gold is something new. Peschier paddled his one-man kayak aggressively …
- conf 0.999, true **World**, predicted **Sports**: Argentina Beats U.S. Men's Basketball Team Argentina defeated the United States team of National Basketball Association stars 89-81 here Friday in the Olympic semi-finals, dethroning the three-time defending champions.
- conf 0.998, true **Business**, predicted **World**: Post-Olympic Greece tightens purse, sells family silver to fill budget holes (AFP) AFP - Squeezed by a swelling public deficit and debt following last month's costly Athens Olympics, the Greek government said it would c…
- conf 0.998, true **Business**, predicted **World**: World briefs LONDON - A man wielding a machete and a knife attacked two security guards at the building housing the headquarters of the British domestic intelligence service MI5 on Friday, police said.

## Head-to-head (7600 test documents)

| | `lora_r16` correct | `lora_r16` wrong |
|---|---:|---:|
| `full_ft` correct | 7054 | 147 |
| `full_ft` wrong | 68 | 331 |

Exact McNemar test on the 215 discordant documents: p = 7.502e-08.
