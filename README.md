![Título](docs/assets/neural-snake-title.png)

<p align="center">
  <strong>Aprendizado por reforço competitivo · Arquitetura adaptativa · Poda estrutural</strong>
</p>

<p align="center">
  <a href="https://github.com/luigicollesi/neural-snake/actions/workflows/ci.yml"><img src="https://github.com/luigicollesi/neural-snake/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch CPU"></a>
  <a href="https://stable-baselines3.readthedocs.io/"><img src="https://img.shields.io/badge/Stable--Baselines3-PPO-2088FF" alt="Stable-Baselines3 PPO"></a>
</p>

<p align="center">
  <a href="#instalação-e-primeiros-passos">Instalação</a> ·
  <a href="#como-utilizar-a-plataforma">Guia de uso</a> ·
  <a href="#base-teórica-da-implementação">Metodologia</a> ·
  <a href="#metodologia-de-recompensas">Recompensas</a> ·
  <a href="#referências-científicas">Referências</a>
</p>

---

Neural Snake é uma plataforma experimental para estudar aprendizado competitivo em Snake, adaptação da capacidade de redes neurais e compressão de políticas treinadas. O agente aprende exclusivamente a partir do estado do jogo e das recompensas ambientais, sem estratégias predefinidas, máscaras de ações ou demonstrações humanas.

O fluxo combina qualificação contra adversários externos, Self-Play populacional, crescimento adaptativo, verificação congelada, poda estrutural e validação independente. O objetivo é encontrar políticas competitivas com o menor custo de inferência compatível com os critérios de desempenho adotados.

**Plataforma desktop em Python, treinamento em CPU e ferramentas CLI para experimentos reproduzíveis.**

## Instalação e primeiros passos

### Requisitos

| Componente | Finalidade |
| --- | --- |
| Python 3.12 ou superior | Ambiente de execução (3.12 é a referência utilizada no CI) |
| PyTorch CPU, Stable-Baselines3 2.9.2, Gymnasium, NumPy e SciPy | Aprendizado e avaliação |
| Tkinter | Interface desktop |
| Git | Código do projeto e download dos adversários |
| Docker | Compilação e execução dos adversários gerenciados em containers |
| Rust/Cargo | Compilação do Snork, se o binário de release ainda não estiver disponível |

O treinamento utiliza CPU; uma GPU CUDA não é necessária. Os requisitos de Docker e Cargo aplicam-se aos adversários automáticos que dependem dessas ferramentas, não ao simulador puro nem ao treinamento local contra checkpoints.

### Linux (Ubuntu/Debian)

~~~bash
sudo apt install git python3-venv python3-tk
git clone https://github.com/luigicollesi/neural-snake.git
cd neural-snake
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m tkinter
~~~

Instale também Docker e Rust, quando necessários, seguindo as instruções oficiais de [Docker Engine](https://docs.docker.com/engine/install/) e [Rust](https://www.rust-lang.org/tools/install). A conta que executará o aplicativo precisa ter acesso ao Docker. Use o pacote de Tkinter correspondente à versão instalada do Python, se necessário.

~~~bash
docker info
cargo --version
python -m neural_snake.dashboard
~~~

### Windows

Instale Python com Tcl/Tk e, para adversários automáticos, Git, Docker Desktop no modo de containers Linux e Cargo quando necessário.

~~~powershell
git clone https://github.com/luigicollesi/neural-snake.git
cd neural-snake
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m neural_snake.dashboard
~~~

O ambiente de referência é Linux. A integração completa no Windows ainda requer validação.

### Atualização e testes

Antes de atualizar, interrompa a sessão com **Parar e salvar**, exporte os modelos e feche o aplicativo. Na pasta do projeto:

~~~bash
git pull origin main
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m neural_snake.dashboard
~~~

## Como utilizar a plataforma

### 1. Escolher o modo de jogo

| Modo | Cobras por partida | Redes independentes | Mínimo de adversários de treino / validação |
| --- | ---: | ---: | ---: |
| 1x1 | 2 | 4 (A–D) | 2 / 1 |
| Battle Royale | 4 | 8 (A–H) | 6 / 3 |

O número de redes da população é diferente do número de cobras de uma partida. Cada rodada de Self-Play divide a população em dois grupos sem sobreposição.

### 2. Configurar os adversários

Abra **Adversários**. Escolha o grupo de cada algoritmo: training (qualificação), validation (avaliação final) ou off (desativado).

| Adversário | Estratégia indicada no catálogo | Grupo padrão |
| --- | --- | --- |
| [Robosnake](https://github.com/smallsco/robosnake) | Alpha-Beta | Treino |
| [Snek](https://github.com/jhawthorn/snek) | Heurísticas | Treino |
| [Snork](https://github.com/wrenger/snork) | Minimax / Flood Fill | Treino |
| [Untimely Neglected Wearable](https://github.com/altersaddle/untimely-neglected-wearable) | Regras / Flood Fill | Treino |
| [Nessegrev Expert](https://github.com/Nettogrof/nessegrev-java-dev) | Minimax / matriz de payoff | Treino |
| [The Very Hungry Caterpillar](https://github.com/TheApX/battlesnake-hungry) | Pathfinding | Treino |
| [Royal Bank of Poogers](https://github.com/calvinl4/battlesnake-winter-2022) | Alpha-Beta | Validação |
| [Hovering Hobbs](https://github.com/coreyja/battlesnake-rs) | Minimax / Flood Fill | Validação |
| [Improbable Irene](https://github.com/coreyja/battlesnake-rs) | MCTS | Validação |

As estratégias são as classificações do catálogo, não um ranking de força comprovado. Os adversários são projetos externos e não fazem parte da política neural.

- **Inicialização automática:** preenche auto para os adversários ativos. O gerenciador baixa ou reutiliza os repositórios, prepara os serviços e testa a comunicação.
- **URL local:** para utilizar um servidor já iniciado, informe, por exemplo, http://127.0.0.1:8103. O aplicativo não gerencia o ciclo de vida desse servidor.
- **Campo vazio:** desativa a entrada. Também é possível escolher off.
- **Importar ZIPs de treino / validação:** acrescenta checkpoints PPO compatíveis como adversários congelados. Importe apenas arquivos confiáveis; a importação utiliza modelos serializados e não deve receber ZIPs desconhecidos.

Clique em **Salvar seleção**. As configurações do catálogo são persistidas em ~/.neural-snake/opponents.json; os ZIPs importados são escolhas da sessão da interface. Não repita a mesma identidade de adversário ou payload de política, nem entre treino e validação. Separar os grupos protege a avaliação final contra o uso direto dos mesmos adversários no aprendizado.

### 3. Configurar as recompensas

Abra **Recompensas** para editar o ganho por turno sobrevivido, o consumo de frutas, as penalizações por causa de morte e as bonificações de vitória. Use **Restaurar padrão** para a configuração de referência ou **Recompensas originais** para um controle experimental com morte −10, fruta +0,1, vitória +10 e demais eventos com recompensa zero. Clique em **Salvar** antes de iniciar a sessão. Consulte a [metodologia de recompensas](#metodologia-de-recompensas) para compreender as relações entre os valores.

### 4. Iniciar e acompanhar

Clique em **Iniciar treinamento**. A interface gera uma seed, inicia o treinador em outro processo e percorre automaticamente as etapas do fluxo.

A primeira preparação pode exigir download de imagens, bibliotecas e compiladores. As instalações existentes são reaproveitadas. Uma falha de preparação interrompe a sessão; nenhum algoritmo indisponível é substituído silenciosamente por uma cobra aleatória.

O painel apresenta a fase atual, porcentagem baseada em objetivos concluídos, tabela de redes, ocupação do tabuleiro, replays de eventos e console de logs. Consulte [métricas e monitoramento](#métricas-e-monitoramento) para interpretar corretamente esses números.

### 5. Parar e salvar

Clique em **Parar e salvar** e aguarde a conclusão da etapa segura. O aplicativo não precisa atingir a convergência para exportar checkpoints intermediários. Durante a poda, mudanças ainda não aprovadas coletivamente são revertidas quando a interrupção é tratada normalmente.

Quando o treinador terminar, escolha **Exportar modelos** → **Todos os modelos** ou uma rede individual → **Exportar**. Salve em um diretório permanente, fora da pasta temporária do sistema. Fechar ou iniciar outra sessão pode descartar os arquivos temporários; exporte antes.

## Base teórica da implementação

A implementação integra seis mecanismos complementares, fundamentados na literatura de aprendizado por reforço e compressão neural.

| Fundamento | Técnica adotada | Benefício pretendido |
| --- | --- | --- |
| Aprendizado on-policy [1, 2, 10] | PPO com clipping, GAE e controle de KL | Limitar mudanças excessivas na política |
| Modelagem de recompensas [9, 10] | Ganhos densos e penalizações diferenciadas, calculados após a ação | Tornar o sinal de aprendizado mais informativo e explicitar prioridades comportamentais |
| Aprendizado multiagente [3] | Self-Play com políticas independentes e coleta em lotes | Adaptar-se a adversários que também evoluem |
| Transferência funcional [4] | Net2Net e convoluções identidade | Ampliar capacidade sem reiniciar o comportamento aprendido |
| Importância estrutural e plasticidade [5–7] | Calibração de ativações, diagnóstico de dormência e poda física | Priorizar a remoção de unidades de baixa contribuição |
| Avaliação estatística [8] | Comparações pareadas, referência congelada e validação reservada | Reduzir o risco de aceitar regressões por acaso |

Os benefícios apresentados são objetivos de engenharia sustentados pela literatura. Os gráficos de arquitetura e custo expressam relações matemáticas do próprio método; exemplos de ativação são explicitamente hipotéticos. Não representam benchmarks de convergência ou desempenho do Neural Snake.

Consulte as [referências científicas](#referências-científicas) para a relação entre cada artigo e sua aplicação.

## Ambiente e regras

O simulador é independente do PyTorch e implementa movimentos simultâneos em um tabuleiro de 15 × 15 (225 células). As cobras começam com comprimento 3 e saúde 100. Há até quatro frutas, repostas quando existe espaço disponível. A saúde diminui por turno e volta a 100 ao comer.

A última sobrevivente vence. Colisões com paredes, corpos, pescoço e falta de saúde são resolvidas pelas regras do jogo. Em disputas cabeça a cabeça, o maior comprimento proposto vence quando é único; empates entre os maiores eliminam os envolvidos. A cauda liberada pode ser ocupada. Os corpos mortos deixam de participar do tabuleiro ativo. A [metodologia de recompensas](#metodologia-de-recompensas) define o sinal escalar entregue ao agente.

O **empate integral** é um evento terminal distinto: todos os participantes originais continuam vivos e seus corpos ocupam as 225 células. A partida também pode terminar com todas as cobras mortas ou pelo limite técnico de 1.000 turnos. Esses empates comuns não certificam o objetivo coletivo.

### Observação e ações

Cada agente recebe um tensor float32 de dimensão 13 × 15 × 15. A própria cobra ocupa os primeiros três canais e as demais aparecem em ordem cíclica. Cada posição de cobra contém:

| Canal por participante | Informação |
| --- | --- |
| Cabeça | Posição da cabeça |
| Corpo | Segmentos ordenados, com valor 1 − k/comprimento |
| Saúde | Saúde normalizada em todo o plano |

O último canal representa as frutas. Os canais de participantes ausentes ou mortos são preenchidos com zeros. No duelo, a adversária utiliza os canais 3–5.

O espaço de ações contém quatro direções absolutas: cima, baixo, esquerda e direita. A rede não recebe máscaras de ações, algoritmos de busca de caminhos, estratégias codificadas, exemplos humanos ou rótulos de ações ideais. As recompensas são calculadas apenas após a execução da ação.

## Metodologia de recompensas

Em aprendizado por reforço, os coeficientes de recompensa definem o objetivo que a política procura otimizar. Não são os pesos sinápticos da rede: estes são aprendidos pelo PPO. A modelagem de recompensas (*reward shaping*) introduz sinais mais frequentes e diferencia as consequências das ações, procurando reduzir a dificuldade de atribuir crédito a decisões individuais [9, 10].

O desenho adota uma escala hierárquica: consequências terminais têm magnitude elevada, enquanto sobrevivência e alimentação oferecem ganhos incrementais. A política continua recebendo somente a observação do tabuleiro e o retorno escalar do ambiente após executar uma ação. Não recebe máscaras de ações, rótulos de colisão como entrada, trajetórias ideais ou correções automáticas de movimentos.

### Distribuição e motivação dos coeficientes

| Evento | Parâmetro | Padrão | Incentivo pretendido |
| --- | --- | ---: | --- |
| Turno concluído vivo | `survival` | +0,01 | Distinguir sobrevivência prolongada de morte imediata |
| Fruta consumida | `fruit` | +0,10 | Buscar alimento, recuperar saúde e aumentar comprimento |
| Inversão fatal | `reverse` | −10 | Aprender a relação entre cabeça e pescoço |
| Colisão com parede | `wall` | −10 | Reconhecer os limites do mapa |
| Colisão com corpo próprio | `self_body` | −9,5 | Evitar trajetórias que intersectam o próprio corpo |
| Colisão com corpo adversário | `other_body` | −9 | Aprender a lidar com obstáculos dinâmicos |
| Fome | `starvation` | −9 | Manter a alimentação antes de esgotar a saúde |
| Disputa de cabeças perdida | `head_to_head` | −8,5 | Distinguir confrontos desfavoráveis sem suprimir excessivamente a interação competitiva |
| Vitória passiva | `win_base` | +10 | Recompensar qualquer vitória válida |
| Bônus de vitória direta | `win_direct_bonus` | +2 | Incentivar participação direta em uma eliminação terminal |
| Vitória direta (total terminal) | Derivado | +12 | Recompensa base mais bônus, uma única vez |
| Empate comum ou integral | Fixo | 0 | Sem bônus terminal; ganhos ocorridos durante o jogo são mantidos |

![Distribuição analítica dos coeficientes de recompensa, com escalas separadas para eventos incrementais e terminais](docs/assets/reward-weights.svg)

Os valores negativos permanecem próximos em magnitude (8,5 a 10): a diferença máxima de 1,5 evita tornar uma forma específica de derrota muito mais atraente do que as demais, mas não elimina esse risco. Uma fruta equivale a dez turnos sobrevividos em recompensa imediata. A bonificação direta é de 20% sobre a vitória base. Essas proporções são escolhas de engenharia, não valores ótimos estabelecidos pela literatura.

### Composição por turno e atribuição de vitória

A recompensa é a soma dos componentes efetivamente ocorridos no turno:

$
r_t = s I_{\mathrm{vivo}} + f I_{\mathrm{fruta}} + d_t + I_{\mathrm{vitória}}(w + b I_{\mathrm{direta}})
$

Os indicadores valem 0 ou 1; $s$, $f$, $w$ e $b$ representam sobrevivência, fruta, vitória base e bônus direto. $d_t$ vale zero sem morte ou a menor penalização (mais negativa) entre as causas simultâneas. Uma fruta consumida no turno fatal é contabilizada; o ganho por sobrevivência não é pago nesse turno.

A vitória é direta se a última sobrevivente participa de pelo menos uma eliminação no turno terminal por colisão de uma adversária com seu corpo ou por vitória em disputa de cabeças. Se as adversárias morrem por outros motivos, a vitória é passiva. Não há bônus por eliminação não terminal nem bônus acumulado por múltiplas eliminações no mesmo turno. O critério é uma atribuição pelas regras do simulador, não uma prova de intenção estratégica do agente.

Exemplos determinísticos com o perfil padrão:

| Evento no turno | Recompensa |
| --- | ---: |
| Movimento concluído vivo | +0,01 |
| Fruta e sobrevivência | +0,11 |
| Fruta e morte por parede | −9,90 |
| Parede e fome simultâneas | −10,00 |
| Vitória passiva sem fruta | +10,01 |
| Vitória direta sem fruta | +12,01 |

### Desconto temporal e equilíbrio dos incentivos

O retorno descontado a partir do instante inicial de uma trajetória é

$
G_0 = \sum_{t=0}^{T-1} \gamma^t r_t, \qquad \gamma=0{,}995.
$

O ganho constante de sobrevivência tem limite descontado de $s/(1-\gamma)=2$; no limite técnico de 1.000 turnos, sua soma descontada é aproximadamente 1,987. Isso mantém o ganho isolado de sobrevivência abaixo da vitória base de +10. A condição $s < (1-\gamma)w$ (0,01 < 0,05) faz com que adiar uma vitória garantida de mesma categoria, sem outros ganhos, reduza o retorno descontado. Ela não garante preferência por qualquer vitória tardia em relação a qualquer derrota ou empate.

Para uma morte por parede no turno $T$, sem frutas, o retorno observado da trajetória terminada é

$
G_0 = 0{,}01\frac{1-\gamma^{T-1}}{1-\gamma} - 10\gamma^{T-1}.
$

![Retorno descontado teórico de vitórias e mortes por parede em função do turno terminal](docs/assets/reward-discount.svg)

O gráfico utiliza exclusivamente as equações do perfil padrão, sem dados de treinamento. A penalização terminal distante perde influência por desconto; a recompensa incremental oferece feedback durante a trajetória. Para encerramentos técnicos por truncamento, o PPO ainda estima o valor futuro pelo Critic; as curvas não representam esse bootstrap.

Uma morte tardia pode superar, em retorno descontado, uma morte imediata de outra categoria. Uma partida longa com muitas frutas também pode superar uma vitória rápida em saldo não descontado ou até em retorno descontado. Essas possibilidades, assim como a preferência por uma morte menos penalizada, exigem avaliação independente da taxa de vitória e da distribuição das causas de morte.

### Relação com PPO e crescimento adaptativo

O PPO utiliza GAE [10] para estimar a vantagem de cada ação a partir dos retornos e das previsões do Critic. No SB3, as vantagens são normalmente normalizadas por minibatch; logo, multiplicar todos os coeficientes por uma constante não implica multiplicar proporcionalmente a atualização do Actor. A escala também afeta o ajuste do Critic. Por isso, as relações entre eventos são mais informativas do que aumentar indiscriminadamente todos os valores.

O controlador adaptativo recebe os ganhos acumulados e a magnitude real da penalização, separadamente, em vez de inferir uma perda fixa pelo resultado. Os limiares de tendência permanecem absolutos; alterações grandes de escala podem mudar a frequência de expansão. Consulte [crescimento adaptativo](#crescimento-adaptativo).

O *reward shaping* adotado altera deliberadamente o objetivo e não é uma transformação potencial do tipo $\gamma\Phi(s')-\Phi(s)$. Portanto, o teorema de invariância de políticas de Ng, Harada e Russell [9] não garante que a política ótima seja preservada. O objetivo competitivo e a ocupação integral do tabuleiro também podem entrar em conflito.

### Configuração e protocolo experimental

O perfil é definido em [rewards.py](neural_snake/rewards.py). A janela **Recompensas** permite editar os dez coeficientes, restaurar os padrões e selecionar o perfil original para comparação. Os ganhos devem ser não negativos, as penalizações estritamente negativas e a vitória base positiva; todos os valores devem ser finitos e ter magnitude de até 1.000. A interface alerta quando o ganho isolado por turno pode incentivar o adiamento de uma vitória.

As preferências são salvas em `~/.neural-snake/rewards.json`. O treinamento populacional fixa uma cópia imutável no início da sessão, aplicada à qualificação, Self-Play, ajuste fino da poda e validação. O perfil é registrado em `population.json` e exportado com os modelos em `rewards.json`. A avaliação congelada da poda utiliza o resultado de empate integral, não a recompensa acumulada, como critério de aceitação. Pela CLI populacional, use `--reward-config caminho.json`.

Para avaliar a distribuição, compare perfis sob arquitetura inicial, adversários, seeds e orçamento de transições equivalentes; controle o crescimento adaptativo quando o objetivo for isolar o efeito dos coeficientes. Meça taxa de vitória, sobrevivência, frutas por partida, frequência de cada causa de morte, entropia, erro do Critic e custo computacional. Acompanhe esses indicadores em janelas sucessivas e em várias seeds, incluindo adversários reservados para avaliação. Nenhum ganho de desempenho é presumido a partir dos gráficos analíticos.

## Arquitetura neural e PPO

A política inicial utiliza uma CNN compartilhada por um Actor e um Critic, com **119.605 parâmetros treináveis** por rede:

~~~mermaid
flowchart LR
    O["Observação<br/>13 × 15 × 15"] --> C1["Conv 3 × 3<br/>16 filtros + ReLU"]
    C1 --> C2["Conv 3 × 3<br/>16 filtros + ReLU"]
    C2 --> F["Flatten"]
    F --> D["Linear<br/>32 unidades + ReLU"]
    D --> A["Actor<br/>4 logits"]
    D --> V["Critic<br/>1 valor"]
~~~

O Actor define uma distribuição de ações; o Critic estima o retorno esperado. O PPO (Proximal Policy Optimization) atualiza os pesos usando trajetórias coletadas pela própria política. GAE (Generalized Advantage Estimation) estima a vantagem de cada ação a partir de recompensas e valores previstos. Na coleta, as ações são amostradas; na verificação, na poda e na validação o agente avaliado escolhe ações deterministicamente.

| Configuração inicial | Valor |
| --- | --- |
| Filtros convolucionais | 16, 16 |
| Unidades densas | 32 |
| Learning rate | 0,0003 |
| Gamma | 0,995 |
| GAE lambda | 0,95 |
| Coeficiente de entropia | 0,01 |
| Target KL | 0,02 |
| Rollout da qualificação | Adaptativo: 32 → 64 → 128 → 256 transições |
| Rollout padrão do treinador headless | 256 transições |
| Minibatch da qualificação (um ambiente) | Até 64, limitado pelo lote efetivamente coletado |
| Épocas PPO | 10 na qualificação; até 5 no Self-Play |

A qualificação usa o coletor de partidas da aplicação; a arquitetura e o PPO são compartilhados com o treinador headless. O target KL é uma heurística de interrupção antecipada do otimizador, não uma garantia de divergência máxima. Os valores são configurações experimentais, não hiperparâmetros cientificamente demonstrados como ótimos para este jogo.

## Fluxo de treinamento

~~~mermaid
flowchart TD
    P["1. Preparar adversários"] --> N["2. Inicializar redes"]
    N --> Q["3. Qualificar cada rede"]
    Q --> S["4. Self-Play populacional"]
    S --> C{"Ciclo completo de<br/>empates integrais?"}
    C -- Não --> S
    C -- Sim --> V["5. Verificação congelada"]
    V --> G{"Todos os jogos<br/>atingiram o objetivo?"}
    G -- Não --> S
    G -- Sim --> R["6. Poda sequencial"]
    R --> A{"População aprovada?"}
    A -- Sim --> H["7. Validação independente"]
    A -- Não --> B["Restaurar redes anteriores"]
    B --> T{"Originais passam<br/>no mesmo ciclo?"}
    T -- Não --> S
    T -- Sim --> H
    H --> E["8. Conclusão e exportação"]
    Q -. "Estagnação" .-> X["Expansão individual"]
    X -. "Retomar" .-> Q
    S -. "Estagnação" .-> Y["Expansão individual"]
    Y -. "Retomar" .-> S
~~~

### 1–2. Preparação e inicialização

Para cada serviço automático, o sistema contabiliza cinco marcos: obtenção do código, compilação ou reaproveitamento do cache, início do serviço, disponibilidade da API e preflight de partida. Para um servidor manual ou checkpoint importado, há um marco correspondente de verificação/carregamento.

Cada rede é inicializada independentemente e recebe um checkpoint inicial. A seed e as configurações da sessão são registradas.

### 3. Qualificação individual

As redes enfrentam os adversários externos em rotação. Cada rede começa com um lote PPO de 32 transições e, se necessário, recebe lotes adicionais até concluir a partida em andamento; isso evita partidas simultâneas nos mesmos serviços externos. Redes qualificadas saem da rotação. Os estados do PPO, a cobertura de vitórias e as métricas de cada rede são preservados. A rotação percorre os adversários em grupos de uma ou três cobras, conforme o modo. A rede precisa acumular vitórias consecutivas cuja cobertura inclua todos os adversários de treino. Uma derrota ou empate reinicia a cobertura e a sequência.

Exemplo: num duelo com seis adversários, vencer quatro adversários consecutivos corresponde a quatro de seis cobertos. Uma derrota zera essa cobertura, mas não apaga os pesos aprendidos.

Cada rede cresce independentemente quando os critérios de estagnação são atendidos. Somente após todas se qualificarem começa o Self-Play. Os serviços externos de treino são encerrados nesse ponto.

#### Lotes adaptativos na qualificação

Cada rede possui uma progressão independente de 32, 64, 128 e 256 transições por lote. O tamanho menor permite atualizar a política mais frequentemente por transição coletada. A política permanece congelada durante cada coleta; os dados são consumidos uma única vez pelo PPO.

O controlador só promove o lote após pelo menos 512 transições treinadas e três janelas não sobrepostas de pelo menos 100 partidas (arredondadas para completar a rotação dos adversários). Ambas as comparações sucessivas precisam satisfazer os critérios de melhoria de saldo, ganhos ou redução de perdas descritos em [crescimento adaptativo](#crescimento-adaptativo). O aumento acontece após uma atualização completa e no fim de um episódio. Estagnação não promove o lote. A evidência é reiniciada após cada promoção ou expansão estrutural, sem reiniciar os pesos ou o otimizador em uma promoção de lote.

O minibatch efetivo é limitado pelo número real de transições, até 64. Lotes finais curtos são treinados sem descartar experiências. O limite KL e os demais hiperparâmetros do PPO permanecem inalterados. A interface apresenta o alvo do lote; os logs, history.csv e batch_schedule.csv registram os tamanhos reais e as promoções. Use `--qualification-batch 32`, `64`, `128` ou `256` para comparar um tamanho fixo com o modo adaptativo padrão.

O aumento é uma heurística experimental baseada em recompensa observada, não uma demonstração causal de que lotes maiores sejam melhores. O Self-Play mantém seu protocolo populacional sincronizado.

### 4. Self-Play populacional

Cada rodada possui duas partidas simuladas sequencialmente. A combinação de grupos cobre todos os subconjuntos possíveis de participantes em um ciclo:

| Modo | Rodadas por ciclo | Partidas por ciclo |
| --- | ---: | ---: |
| 1x1 | 3 | 6 |
| Battle Royale | 35 | 70 |

Cada participante recebe as recompensas configuradas para a sessão. As políticas ficam fixas durante a coleta de um lote. O PPO independente acumula trajetórias completas até atingir um dos critérios:

- 256 transições para **cada** rede;
- 1.024 transições para **qualquer** rede (limiar flexível, pode ser ultrapassado ao concluir uma partida);
- 32 rodadas coletadas.

As vantagens GAE são calculadas por trajetória antes da concatenação, evitando misturar retornos de episódios distintos. Cada lote é consumido em uma única rodada de otimização, com até cinco épocas PPO; não se reutilizam dados de políticas antigas em lotes posteriores. A coleta restante é processada antes da verificação ou parada segura. Buffers curtos são compactados para liberar memória.

A expansão é analisada após atualizações completas do PPO. Quando todas as partidas de um ciclo de aprendizado alcançam empate integral, o treinador passa à verificação.

### 5. Verificação congelada

Todas as redes são congeladas, usam ações determinísticas e disputam um novo ciclo completo com seeds novas. O objetivo é novamente obter empate integral em todas as partidas. Se algum jogo falhar, o aprendizado recomeça.

O termo **convergência** neste projeto significa o cumprimento desse critério operacional. Não é uma demonstração matemática de convergência do PPO ou de uma estratégia ótima.

### 6. Poda e 7. validação

Após a verificação começa a [poda estrutural automática](#poda-estrutural-automática). A arquitetura deixa de crescer e passa a ser reduzida, uma rede por vez.

Somente após a aprovação da população compactada — ou da população original restaurada — são iniciados os adversários reservados para validação. Cada agente é avaliado sem atualização dos pesos, com seeds separadas. O padrão é 20 rodadas de avaliação, cada uma percorrendo os grupos gerados para o conjunto reservado: 20 × teto(número de adversários / vagas de adversários por partida).

O relatório informa vitórias, taxa de vitória, desempenho por adversário e resultados das partidas. A conclusão exige que a avaliação seja executada integralmente; não há um limiar obrigatório de taxa de vitória na validação final.

## Crescimento adaptativo

O crescimento orientado por tendência de recompensa procura conciliar capacidade representacional e custo computacional. A arquitetura é ampliada individualmente quando a melhoria observada permanece insuficiente.

### Monitoramento por partida

Para cada jogo concluído, calcula-se a bonificação B (sobrevivência, frutas e vitórias), a penalização P (morte, como magnitude positiva) e o saldo R = B − P. Esses valores são métricas de diagnóstico; não alteram os sinais de recompensa entregues ao PPO.

Três janelas consecutivas de pelo menos 100 partidas, ajustadas ao período de rotação, são utilizadas para comparar as médias. A rede precisa ter recebido pelo menos 4.096 transições treinadas desde a inicialização da fase ou última expansão.

Para comparar duas janelas, definem-se ΔR e ΔB como seus aumentos de saldo e bônus, e ΔP como a redução da penalização. Uma comparação é considerada suficientemente positiva quando pelo menos uma condição é atendida:

| Critério | Condição |
| --- | --- |
| Saldo | ΔR ≥ 0,25 |
| Bônus | ΔB ≥ 0,10, ΔP > −0,25 e ΔR ≥ 0 |
| Penalização | ΔP ≥ 0,25, ΔB > −0,10 e ΔR ≥ 0 |

Se nenhuma condição for satisfeita em **duas comparações consecutivas** entre as três janelas, a rede pode expandir. Uma melhora isolada em bônus não esconde uma piora maior nas perdas. Uma partida que atravessa uma mudança de arquitetura durante a qualificação não entra na nova janela, mas continua sendo usada pelo PPO e pelas estatísticas do jogo.

### Expansão com preservação do conhecimento

A expansão é inspirada no método **Net2Net** [4]. Em duas expansões sucessivas, aumenta-se a largura dos filtros convolucionais e da camada densa em 25%, arredondando para cima. Na terceira, adiciona-se uma convolução identidade com a largura da camada precedente. A sequência se repete. O gráfico quantifica as primeiras expansões e apresenta dois candidatos hipotéticos de compressão, com contagens calculadas diretamente das dimensões da CNN.

![Contagem analítica de parâmetros por arquitetura](docs/assets/architecture-capacity.svg)

Os filtros e neurônios duplicados recebem pesos transferidos. Os pesos de saída são divididos pela multiplicidade de cada unidade, preservando a função inicialmente. Pequenas perturbações compensadas quebram a simetria entre cópias e permitem que aprendam representações diferentes. A nova convolução é inicializada como identidade sobre as ativações não negativas da ReLU.

Antes de aceitar a troca:

1. Salva-se um backup pré-expansão da rede.
2. Cria-se a nova arquitetura e transferem-se os pesos.
3. Comparam-se logits do Actor e valores do Critic em 32 estados iniciais, 32 estados sintéticos e até 32 observações reais recentes.
4. Exige-se erro absoluto máximo de 10⁻⁴ e valores finitos. Caso contrário, preserva-se a política original.

O otimizador é reinicializado para as novas dimensões. O ambiente ativo e o contador de transições são preservados; as janelas de tendência são reiniciadas. Cada expansão é registrada em growth.csv.

Uma proteção de quatro milhões de parâmetros por rede impede a criação automática de uma arquitetura acima desse valor. Não é uma meta obrigatória de crescimento nem um limite de partidas. Caso a próxima expansão ultrapasse a proteção, a rede continua aprendendo com a arquitetura existente. O limite é um parâmetro interno do controlador adaptativo.

### Plasticidade e neurônios dormentes

Inspirado nos estudos de Sokar et al. [6] e Dohare et al. [7], o sistema registra a fração de unidades cuja atividade média normalizada pela média da camada é ≤ 0,1. São diagnósticos de utilização, calculados com observações reais do próprio aprendizado. Um neurônio pouco ativo nessa amostra não é necessariamente inútil em todos os estados.

A dormência ainda não aciona reinicialização automática de unidades. O controlador usa tendências de recompensa, não uma prova estatística de que falta capacidade. No Self-Play, os adversários também aprendem; portanto, a tendência mede desempenho relativo a um ambiente que muda.

## Poda estrutural automática

A poda busca uma arquitetura fisicamente menor após o aprendizado. Não se trata apenas de mascarar ou zerar pesos: filtros e unidades são removidos, e os tensores dependentes passam a ter dimensões menores.

### Ordem da população

Os modelos originais são salvos antes da poda. A rede A é reduzida enquanto B, C e as demais estão congeladas. A rede B é reduzida usando a rede A já compactada e as demais congeladas. O processo continua até a última rede.

~~~mermaid
flowchart LR
    A["Podar A<br/>B, C, D congeladas"] --> B["Podar B<br/>A reduzida + C, D"]
    B --> C["Podar C<br/>A, B reduzidas + D"]
    C --> D["Podar D<br/>A, B, C reduzidas"]
    D --> G["Auditoria coletiva"]
~~~

O mesmo princípio se aplica à população de oito redes. Nenhuma rede atua como professor que fornece respostas corretas; as redes congeladas participam de partidas com as regras originais.

### Importância funcional

A seleção estrutural calibra a importância das unidades com até 128 estados vivos amostrados por reservoir sampling em até quatro partidas congeladas, separadas dos testes de certificação. As ativações são medidas em lotes pequenos, sem gradientes.

Para cada unidade, calcula-se uma contribuição aproximada:

    importância = média(|ativação após ReLU|) × soma(|pesos de saída|)

Para a camada densa, as massas de pesos dos heads Actor e Critic são normalizadas separadamente antes de somadas. O cálculo é local a cada camada. Unidades menos relevantes para os estados observados são priorizadas para remoção, e os escores são recalculados após cada redução aceita.

![Exemplo didático de importância funcional dos neurônios](docs/assets/neuron-importance.svg)

A heurística é inspirada em pesquisas de importância e plasticidade [5–7]. Não implementa a aproximação de Taylor de Molchanov et al. nem garante encontrar os filtros ótimos. A ferramenta manual resize prune, sem calibração, continua usando magnitude L2 dos pesos de entrada.

### Busca e recuperação do desempenho

~~~mermaid
flowchart TD
    A["Calibrar rede atual"] --> B["Candidato: reduzir larguras em ~20%"]
    B --> C["Triagem em todas as combinações"]
    C --> D{"Passou?"}
    D -- Não --> F["Ajuste fino PPO<br/>2.048 transições"]
    F --> G{"Nova triagem passou?"}
    G -- Não --> J["Rejeitar e tentar redução menor"]
    G -- Sim --> L["Checar parâmetros e latência"]
    D -- Sim --> L
    L --> M{"Menor e mais rápido?"}
    M -- Não --> J
    M -- Sim --> H["Auditoria pareada de 800 jogos"]
    H --> I{"Não inferior?"}
    I -- Sim --> K["Aceitar candidato"]
    I -- Não --> J
    K --> A
    J --> N{"Há outra redução viável<br/>para testar?"}
    N -- Sim --> C
    N -- Não --> O["Encerrar busca desta rede"]
~~~

A busca tenta reduzir as larguras simultaneamente em aproximadamente 20% (arredondamento para baixo, mínimo de uma unidade por camada). Se as propostas não passam, testa remover uma unidade ou filtro de cada camada individualmente. A profundidade é preservada. O ranking determina quais unidades permanecem.

Candidatos que falham na triagem podem receber ajuste fino de 2.048 transições PPO contra as redes atuais congeladas. A rotação percorre todas as combinações de adversários. As recompensas não mudam e não há imitação supervisionada. Após o ajuste fino, a triagem é repetida.

### Critérios de aceitação

| Requisito | Implementação |
| --- | --- |
| Compressão | Menos parâmetros treináveis |
| Eficiência | Mediana da razão de latência menor que 1 em três comparações alternadas de inferência |
| Objetivo coletivo | Empate integral em cada combinação de triagem |
| Comparação estatística | Até 800 cenários pareados novos por candidato |
| Referência | A rede original anterior à poda, com os mesmos pares congelados |
| Regressão observada | Rejeição imediata se o candidato falha onde a referência tem empate integral |
| Não inferioridade | Limite inferior conservador ≥ −0,005, com confiança nominal de 95% por avaliação |

O teste utiliza as mesmas seeds, participantes e posições para comparar o candidato e sua referência. Quando o candidato obtém empate integral, não pode haver perda pareada nesse indicador binário; a partida de referência pode ser omitida. Ganhos não observados são tratados conservadoramente como empates. Quando o candidato falha, a referência é executada. O custo para uma avaliação completa é de 800 + F partidas, em que F é o número de falhas do candidato. A economia máxima é de 50% das partidas de comparação, não necessariamente de 50% do tempo total da poda.

![Custo analítico da comparação pareada](docs/assets/paired-evaluation.svg)

O intervalo utiliza limites binomiais exatos conservadores sobre resultados discordantes. O nível de confiança é por avaliação, não uma garantia simultânea sobre todas as tentativas adaptativas. A margem é de 0,5 ponto percentual no indicador de empate integral; não é margem de acurácia de classificação nem de vitória contra todos os adversários possíveis.

### Certificação da população

Ao terminar a busca de todas as redes, executa-se um ciclo congelado novo com todas as combinações e, caso haja reduções, uma auditoria coletiva independente de 800 cenários contra a população original. Os modelos originais são carregados apenas quando necessários para uma partida de referência. As alterações passam a ser os checkpoints principais somente após aprovação coletiva.

Se o teste coletivo falhar, restaura-se a população pré-poda e repete-se o ciclo de verificação nas mesmas condições. Se a população restaurada também falhar, volta-se ao Self-Play. A validação externa só começa após essa proteção.

O resultado é o menor tamanho encontrado pela busca local e pelas tentativas avaliadas, não um mínimo global. Reduções podem ser rejeitadas por qualidade ou latência; uma rede pode terminar com o tamanho original.

## Métricas e monitoramento

### Progresso no painel

| Fase | Significado da porcentagem |
| --- | --- |
| Preparação | Marcos reais de inicialização dos adversários concluídos |
| Redes | Checkpoints iniciais criados e salvos |
| Qualificação | Cobertura da sequência de vitórias de todas as redes |
| Self-Play | Empates integrais alcançados no ciclo atual |
| Verificação | Empates integrais confirmados no ciclo congelado |
| Poda | Redes revisadas mais a verificação coletiva |
| Validação | Partidas de avaliação concluídas |

As porcentagens podem diminuir após derrotas ou reinício de ciclos. Não são previsões de tempo restante. Durante a poda, a redução percentual de parâmetros por rede é distinta do progresso da fase.

A tabela mostra a quantidade de parâmetros, o estado individual, as taxas de vitórias, os empates integrais, o saldo recente e a taxa de vitória na validação. O gráfico mostra a ocupação de até 600 partidas recentes do Self-Play.

### Destaques e console

Cada rede possui um quadro de replay independente, com contadores M (morte), V (vitória), I (empate integral) e F (fruta). Clique nos contadores para repetir o último evento disponível daquela categoria. Cada clipe mantém até seis frames anteriores e três posteriores ao evento, quando disponíveis, na mesma partida.

Os destaques vêm de acontecimentos reais, não de partidas inventadas. São amostrados para visualização a aproximadamente quatro frames por segundo, sem impor essa velocidade ao treinamento. Os contadores incluem as fases monitoradas; as legendas distinguem a origem dos eventos. A interface não é uma transmissão de todas as partidas.

O console integrado acompanha train.log incrementalmente, com opção **Seguir logs**. O painel limita o histórico de exibição e o tamanho das leituras; o arquivo original permanece completo. O botão **Logs** permite consultar o trecho recente do log.

### Diagnóstico de aprendizado

| Métrica | Interpretação |
| --- | --- |
| Bônus / penalização / saldo médio | Tendência das recompensas reais por partida |
| Taxa de vitória | Frequência de vitórias, dependente do conjunto de adversários |
| Tempo médio de sobrevivência | Turnos concluídos vivo, excluindo o turno fatal |
| Frutas por partida | Consumo efetivo, inclusive no turno fatal |
| Diagnóstico de crescimento | Janelas e passos mínimos, tendência de melhoria ou motivo do bloqueio |
| Ocupação e empates integrais | Progresso do objetivo coletivo |
| Approx KL | Magnitude aproximada da mudança de política no PPO |
| Clip fraction | Fração das razões de probabilidade atingidas pelo clipping |
| Entropy loss | Diagnóstico de exploração (negativo da entropia) |
| Explained variance | Qualidade explicativa das previsões do Critic |
| Value loss | Erro da função de valor |
| Optimizer epochs | Épocas acumuladas de otimização |
| Transições em coleta | Dados ainda pendentes da atualização PPO |
| Parâmetros e latência | Capacidade estrutural e custo da inferência |

A taxa de vitória sozinha, especialmente contra agentes aleatórios, não demonstra capacidade competitiva. A interpretação deve considerar adversários, seeds, quantidade de experiências, arquitetura e incerteza.

## Checkpoints e exportação

A interface utiliza um diretório privado temporário da sessão, normalmente abaixo de /tmp no Linux. O caminho aparece no painel. Não existe retomada integral da população pela interface.

| Arquivo | Conteúdo |
| --- | --- |
| model_A.zip … model_H.zip | Checkpoints PPO principais dos membros existentes |
| rewards.json | Perfil de recompensas utilizado na sessão |
| population.json | Fases, estado individual, configurações, tendências e auditoria coletiva |
| self_play.csv | Resultados das partidas do Self-Play |
| validation.json | Resultados agregados da avaliação reservada |
| A/history.csv etc. | Métricas da qualificação de cada rede |
| A/matches.csv etc. | Uma linha por partida: adversários, resultado, turnos jogados/sobrevividos, frutas, causas de morte, tipo de vitória, ganhos, perdas, recompensa, passos e parâmetros |
| self_play_matches.csv | Uma linha por participante em cada partida de Self-Play |
| A/growth.csv etc. | Histórico de expansões e verificações de equivalência |
| A/pruning.csv etc. | Tentativas de redução, parâmetros, avaliações e aceitação |
| A/live.json etc. | Telemetria recente da qualificação |
| highlights_A.json etc. | Últimos clipes de eventos e seus contadores |
| train.log | Log da sessão |

Nem todos os arquivos existem desde a primeira fase. Há ainda checkpoints periódicos de qualificação e backups pré-expansão e pré-poda.

Os checkpoints são gravados após atualizações do PPO e substituídos atomicamente por arquivo. A qualificação populacional retém três checkpoints periódicos recentes por rede. No Self-Play, os salvamentos periódicos são considerados ao fim de cada ciclo quando se atingem 60 segundos ou 8.192 novas transições de alguma rede, com salvamentos obrigatórios antes da verificação e da parada segura. Uma falha abrupta pode perder as experiências posteriores ao último salvamento.

O ZIP da população contém os ZIPs individuais, o manifesto checkpoint_manifest.json, population.json e os relatórios CSV/JSON disponíveis. O manifesto registra os passos e a origem dos checkpoints selecionados, inclusive os recuperados. Extraia os ZIPs individuais antes de usá-los em outras ferramentas. A exportação verifica a integridade dos arquivos; não garante uma retomada idêntica de toda a população após falha abrupta.

Os ZIPs individuais preservam a política e o otimizador. A exportação do Actor para TorchScript é separada e apropriada para inferência, não para retomar o PPO.

## Comparação experimental DDQN (1×1)

**Experimento 1x1** agora executa A: Double DQN controle, B: DDQN + PER proporcional (alpha 0,6; beta 0,4→1), C: Dueling DDQN (valor + vantagem centralizada), D: DDQN N-step (3 passos, replay nativo SB3). A CNN, recompensas e demais hiperparâmetros são mantidos. O orçamento padrão é 65.536 por rede, configurável até 1.048.576. Avaliação greedy separada no passo zero, a cada 4.096 transições e no fim, 120 partidas por rede, mesmas seeds e rotação de adversários selecionados; adversários externos podem não ser determinísticos. O painel mostra métricas da última avaliação e a curva de avaliação; `comparison.csv` preserva métricas de treino e separa mortes finais por ação exploratória ou greedy. `evaluation.csv` e `evaluation_matches.csv` são incluídos na exportação. A avaliação reutiliza os adversários selecionados em serviços separados, não é validação contra adversários inéditos. Quatro replays podem consumir cerca de 0,8 GB de RAM só para observações float32; avaliações acrescentam tempo. ZIPs preservam pesos e otimizador, não o replay nem retomada exata.

CLI: `python -m neural_snake.experiment --suite ddqn --opponent battlesnake:snek@auto --opponent battlesnake:snork@auto --steps 65536 --output runs/ddqn`.

Referências: [PER](https://arxiv.org/abs/1511.05952), [Dueling](https://arxiv.org/abs/1511.06581), [Rainbow](https://arxiv.org/abs/1710.02298), [SB3 DQN 2.9.2](https://stable-baselines3.readthedocs.io/en/v2.9.2/modules/dqn.html).

## Comparação experimental anterior (1×1)

Selecione **Experimento PPO 1x1** na interface para acompanhar quatro métodos no mesmo painel, independentemente da qualificação populacional:

| Rede | Método |
| --- | --- |
| A | PPO com coletor do projeto, Critic com coeficiente 0,5 |
| B | Mesmo PPO, coeficiente do Critic reduzido para 0,1 |
| C | PPO com coleta e treinamento nativos do Stable-Baselines3 |
| D | Double DQN com replay uniforme e rede-alvo |

O orçamento padrão é de 65.536 transições por rede, intercaladas em blocos de 256 (uma rede executa por vez). Os três PPOs usam lotes fixos de 32 para isolar as diferenças entre Critic e coletor. Não há crescimento, promoção de lote, poda ou requisito de vitórias consecutivas nesse modo. O Double DQN utiliza a mesma CNN como extrator, quatro valores Q, replay de 8.192 transições, início da otimização após 512 transições, minibatch 32, atualização a cada quatro transições, rede-alvo sincronizada a cada 512 e exploração epsilon-greedy de 1 a 0,05 na primeira metade do orçamento. A seleção da ação do alvo usa a rede online e a avaliação usa a rede-alvo ([van Hasselt et al., 2016](https://arxiv.org/abs/1509.06461)); não é DQN convencional nem replay priorizado.

Cada rede possui seu próprio ambiente e instâncias de adversários automáticos, para preservar partidas em andamento durante a rotação. Endpoints manuais não são aceitos; checkpoints locais congelados são permitidos. A preparação pode consumir mais memória que a qualificação normal. Todas as redes recebem o mesmo perfil de recompensas e seed inicial; episódios podem divergir conforme as ações. A interface exibe taxa de vitória recente, sobrevivência, frutas, saldo e curvas por transições. A comparação de treino não substitui avaliação congelada independente com múltiplas seeds.

`comparison.csv`, os históricos e os quatro checkpoints são exportáveis. Os checkpoints identificam seu algoritmo no arquivo de dados. O carregador `neural_snake.network.load_model` seleciona PPO ou Double DQN automaticamente. A avaliação CLI aceita `--players 2` e `--reward-config`. A exportação TorchScript retorna logits para PPO e valores Q para Double DQN (argmax para ação determinística). O manifesto ZIP registra algoritmo, transições e SHA-256 de cada checkpoint. Os modelos do experimento são verificados por recarregamento antes da substituição atômica: tensores de política, otimizador, saídas e ações determinísticas devem coincidir. A parada manual termina a rotação atual para manter o orçamento igual entre redes. O replay é mantido entre blocos da sessão, mas não é exportado; o ZIP D não permite retomada exata do experimento. Os utilitários de redimensionamento e poda permanecem exclusivos para PPO.

```bash
python -m neural_snake.experiment --suite legacy --opponent battlesnake:snek@auto --opponent battlesnake:snork@auto --steps 65536 --output runs/experiment
```

## Experimentos por linha de comando

O modo desktop é o fluxo completo automático. As ferramentas CLI também permitem experiências menores e controladas, com novos diretórios de saída para não sobrescrever modelos.

### Treino individual e avaliação

~~~bash
python -m neural_snake.train --steps 16384 --envs 4 --seed 42 --output runs/first
python -m neural_snake.evaluate runs/first/model.zip --games 100
~~~

O comando train treina uma política (por padrão em partidas de quatro cobras), com orçamento de passos. Sem checkpoints adversários, utiliza ações aleatórias como baseline. O PPO pode arredondar o orçamento para completar rollouts.

### Fluxo populacional sem interface

~~~bash
python -m neural_snake.population \
  --players 2 --matches 0 --seed 42 \
  --opponent battlesnake:robosnake@auto \
  --opponent battlesnake:snek@auto \
  --validation battlesnake:battlesnake-minimax@auto \
  --output runs/population-01
~~~

Este comando usa dois adversários de treino e um de validação para o duelo, executando o fluxo populacional completo. Os argumentos --opponent e --validation são repetíveis e aceitam checkpoints compatíveis ou referências Battlesnake locais/automáticas. --players 4 exige seis adversários de treino e três de validação. --matches 0 não impõe limite de qualificação; um valor positivo limita as partidas por rede nessa fase, não todo o Self-Play. --validation-rounds define o número de rodadas reservadas. --channels e --features definem a arquitetura inicial.

O módulo neural_snake.match_train oferece qualificação/validação de uma política por orçamento de partidas. Ele também aceita --resume para uma rede individual; não executa o controlador populacional completo. Para consultar parâmetros, use:

~~~bash
python -m neural_snake.population --help
python -m neural_snake.match_train --help
~~~

Para solicitar uma parada segura de uma sessão populacional CLI, crie stop.request na pasta de saída da sessão, em vez de matar o processo abruptamente.

### Transformações estruturais manuais

~~~bash
python -m neural_snake.resize grow runs/first/model.zip --channels 24 24 24 --features 48 --output runs/wider
python -m neural_snake.resize prune runs/wider/model.zip --channels 16 16 16 --features 32 --output runs/smaller
python -m neural_snake.train --resume runs/smaller/model.zip --opponent runs/first/model.zip --steps 16384 --output runs/tuned
python -m neural_snake.compare runs/first/model.zip runs/tuned/model.zip --opponent runs/first/model.zip --games 10000 --output runs/comparison.json
python -m neural_snake.export runs/tuned/model.zip runs/actor.pt
~~~

No modo manual, a comparação usa taxa de vitória contra baselines aleatórios e checkpoints congelados, com limite pareado conservador e correção Bonferroni entre adversários. A aceitação exige não inferioridade, menos parâmetros do Actor e menor latência mediana. Não promove automaticamente o candidato. Essa avaliação competitiva é diferente da certificação de empate integral usada na poda populacional.

As camadas identidade adicionadas por grow devem ter a mesma largura da última convolução transferida. Prune mantém a profundidade e exige larguras que não aumentem. Ambas as operações reinicializam o otimizador. O arquivo actor.pt é um modelo TorchScript que recebe lotes de observações float32 e retorna quatro logits por observação.

### Retomar e usar modelos históricos

~~~bash
python -m neural_snake.train --resume runs/first/model.zip \
  --opponent runs/wider/model.zip --opponent runs/tuned/model.zip \
  --steps 16384 --output runs/continued
~~~

O resume restaura política e otimizador pelo SB3, mas inicia novos jogos e fluxos de RNG; as opções de arquitetura inicial são ignoradas. Não representa continuação bit a bit. Os oponentes históricos congelados estão disponíveis na CLI e nos workflows; uma liga histórica automática ainda não faz parte do Self-Play populacional.

## GitHub Actions

- **Train model → Run workflow:** treino individual por passos (1.024 a 1.000.000), seed e arquitetura inicial. Use resume_run_id para retomar um artefato existente; opponent_run_ids aceita até oito IDs históricos, e frozen_opponent permite enfrentar também o checkpoint retomado.
- **Resize model → Run workflow:** selecione source_run_id, grow/prune, larguras, ajuste fino opcional e avaliação. Use champion_run_id para conservar uma referência original ao longo de reduções sucessivas, e evaluation_seed para controlar a avaliação.
- **CI:** testes do simulador, ambiente, treinamento, gestão dos serviços, interface, redimensionamento, auditoria e exportação, além de execuções curtas de verificação.

Os workflows de pesquisa são manuais e possuem orçamento limitado. O artefato training contém modelos e resultados do treino; o workflow de resize gera candidatos e relatórios, não uma promoção automática. Preserve artefatos importantes fora do GitHub Actions, pois possuem retenção limitada. O CI não executa o ciclo populacional até a convergência e não comprova desempenho competitivo.

## Referências científicas

A plataforma combina resultados da literatura com decisões de engenharia próprias. As referências fundamentam os mecanismos, não comprovam a eficácia específica desta implementação em Snake.

| Referência | Aplicação |
| --- | --- |
| [1] Schulman et al., *Proximal Policy Optimization Algorithms* (2017). [Artigo](https://arxiv.org/abs/1707.06347) | PPO, clipping e atualização por lotes |
| [2] Engstrom et al., *Implementation Matters in Deep Policy Gradients* (ICLR 2020). [Artigo](https://arxiv.org/abs/2005.12729) | Importância dos detalhes de implementação e estabilidade |
| [3] Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (NeurIPS 2022). [Artigo](https://proceedings.neurips.cc/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html) | Motivação para controlar a reutilização das trajetórias e as épocas PPO; aqui utiliza-se PPO independente, não MAPPO |
| [4] Chen, Goodfellow e Shlens, *Net2Net: Accelerating Learning via Knowledge Transfer* (ICLR 2016). [Artigo](https://arxiv.org/abs/1511.05641) | Crescimento com preservação inicial da função |
| [5] Molchanov et al., *Importance Estimation for Neural Network Pruning* (CVPR 2019). [Artigo](https://openaccess.thecvf.com/content_CVPR_2019/html/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.html) | Motivação para poda estruturada baseada em importância |
| [6] Sokar et al., *The Dormant Neuron Phenomenon in Deep Reinforcement Learning* (ICML 2023). [Artigo](https://proceedings.mlr.press/v202/sokar23a.html) | Diagnóstico da atividade dos neurônios |
| [7] Dohare et al., *Loss of Plasticity in Deep Continual Learning* (Nature 2024). [Artigo](https://doi.org/10.1038/s41586-024-07711-7) | Plasticidade e medidas de contribuição de unidades |
| [8] Agarwal et al., *Deep Reinforcement Learning at the Edge of the Statistical Precipice* (NeurIPS 2021). [Artigo](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html) | Necessidade de avaliações com incerteza e múltiplas seeds |
| [9] Ng, Harada e Russell, *Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping* (ICML 1999). [Artigo](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf) | Limites do reward shaping e risco de modificar a política ótima |
| [10] Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (ICLR 2016; preprint 2015). [Artigo](https://arxiv.org/abs/1506.02438) | Estimativa de vantagens, desconto e atribuição temporal |

Documentação técnica: [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html), [Gymnasium](https://gymnasium.farama.org/) e [PyTorch](https://docs.pytorch.org/). A dependência efetiva do SB3 está fixada no pyproject.toml.

## Estrutura do projeto

| Módulo | Responsabilidade |
| --- | --- |
| [game.py](neural_snake/game.py) / [env.py](neural_snake/env.py) | Simulador, recompensas, Gymnasium e observações |
| [rewards.py](neural_snake/rewards.py) | Perfis de recompensa, validação e persistência dos coeficientes |
| [network.py](neural_snake/network.py) | CNN, factory PPO, adversários congelados e métricas do otimizador |
| [population.py](neural_snake/population.py) | Orquestração do fluxo populacional |
| [match_train.py](neural_snake/match_train.py) / [train.py](neural_snake/train.py) | Coletores por partidas e passos |
| [self_play.py](neural_snake/self_play.py) / [tournament.py](neural_snake/tournament.py) | Experiências simultâneas, lotes e combinações |
| [reward_stats.py](neural_snake/reward_stats.py) | Estatísticas e critérios de melhoria compartilhados |
| [ppo_batch.py](neural_snake/ppo_batch.py) | Compactação de rollouts e otimização PPO compartilhada |
| [batch_schedule.py](neural_snake/batch_schedule.py) | Progressão de lotes da qualificação por tendência de recompensa |
| [adaptive.py](neural_snake/adaptive.py) | Tendência de recompensas e crescimento automático |
| [resize.py](neural_snake/resize.py) | Transferência de pesos, expansão e remoção física |
| [importance.py](neural_snake/importance.py) | Calibração de ativações e contribuição neural |
| [pruning.py](neural_snake/pruning.py) | Busca de redução, ajuste fino e certificação coletiva |
| [compare.py](neural_snake/compare.py) / [evaluate.py](neural_snake/evaluate.py) | Avaliação pareada, desempenho e latência |
| [rotation.py](neural_snake/rotation.py) | Rotação, cobertura e separação dos adversários |
| [opponents.py](neural_snake/opponents.py) / [opponent_manager.py](neural_snake/opponent_manager.py) | Catálogo, API e gestão dos serviços |
| [checkpoint.py](neural_snake/checkpoint.py) / [export.py](neural_snake/export.py) | Persistência, recuperação e Actor TorchScript |
| [dashboard.py](neural_snake/dashboard.py) / [telemetry.py](neural_snake/telemetry.py) / [highlights.py](neural_snake/highlights.py) | Interface, métricas, logs e replays |
| [tests/](tests/) | Testes de regressão |
| [docs/design.md](docs/design.md) | Contratos técnicos e detalhes de operação |

## Limitações e próximos experimentos

- O perfil de recompensas altera o objetivo otimizado; seus valores padrão são hipóteses experimentais, não ótimos comprovados. A recompensa por vitória individual e o objetivo coletivo de preencher o tabuleiro não são perfeitamente alinhados. O treinamento pode não convergir e não tem prazo garantido.
- A expansão é acionada por heurísticas de tendência, sem demonstrar que mais parâmetros resolvem a estagnação. A utilidade de cada expansão deve ser testada contra arquiteturas fixas com orçamentos equivalentes.
- A poda minimiza larguras localmente e preserva profundidade; não existe prova de tamanho mínimo global. O ajuste fino e as auditorias podem ser demorados. A métrica certificada é empate integral, não a preservação universal da força competitiva.
- Os testes estatísticos têm confiança nominal por candidato. Resultados finitos não demonstram ausência absoluta de perdas. A seleção de múltiplos candidatos exige cuidado com multiplicidade e confirmação independente.
- A liga histórica automática, reciclagem de neurônios dormentes, poda de camadas completas e retomada integral da população ainda não estão implementadas.
- É necessário medir ganho real de tempo, memória, taxa de vitória, ocupação e convergência em várias seeds, mantendo os adversários e o orçamento de experiências comparáveis.
- Os adversários externos não são distribuídos no projeto. O preflight verifica comunicação e compatibilidade inicial, não comprova força competitiva, compatibilidade em partidas inteiras ou segurança da cadeia de dependências. Consulte as licenças originais antes de redistribuir seus códigos ou imagens.

O projeto é um laboratório experimental: testes automatizados verificam contratos e regressões, não substituem experimentos prolongados. A próxima etapa de pesquisa é comparar configurações com várias seeds e intervalos de confiança, incluindo custo computacional e qualidade do desempenho.

