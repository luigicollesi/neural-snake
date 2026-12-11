# Contratos técnicos e operação

Este documento complementa o [README](../README.md), que descreve o fluxo e os algoritmos adotados pelo projeto. Não é uma especificação de funcionalidades planejadas.

## Contratos do simulador

- Coordenadas (x, y); ações absolutas na ordem cima, baixo, esquerda, direita. O motor recebe quatro ações mesmo nos duelos, com posições não utilizadas inativas.
- O movimento, o crescimento e a saúde são calculados antes da resolução simultânea das colisões. Qualquer cabeça em um segmento não-cabeça proposto é eliminada. Cabeças concorrentes com comprimentos empatados no máximo são eliminadas; a regra de cabeça a cabeça não anula outras colisões. A fruta pode ser consumida no turno fatal.
- Um empate integral exige a sobrevivência de todos os participantes originais e ocupação de todas as células. O limite de 1.000 turnos não conta como empate integral por si só. Para agentes vivos, o encerramento pelo limite técnico é tratado como truncamento e permite bootstrap do Critic; morte e vitória encerram o episódio do agente.
- A observação e o espaço de ações não dependem do perfil de recompensas. O motor resolve os eventos antes de atribuir ganhos e perdas; as causas são metadados de diagnóstico e não canais da observação. Não se introduzem máscaras de ações, conhecimento estratégico programado ou supervisão por um adversário.
- O perfil populacional é imutável por sessão e registrado em rewards.json. Na qualificação e no Self-Play, o crescimento recebe os componentes acumulados de ganho e perda do simulador. A magnitude absoluta dos limiares de crescimento não é reescalada quando se editam recompensas. O ajuste fino da poda usa o perfil da sessão; seus testes congelados verificam o empate integral independentemente do saldo.

## Contratos de aprendizado e transformação

- Os controladores de lote e crescimento compartilham os critérios de melhoria de recompensa em reward_stats.py. A coleta de qualificação e Self-Play compartilha as rotinas de compactação e otimização de lotes em ppo_batch.py, preservando os limites de épocas de cada fase.
- O PPO é on-policy: os pesos ficam fixos durante a coleta de um lote e suas trajetórias são usadas em uma única rodada de otimização. A coleta de qualificação pode cruzar episódios; o Self-Play acumula trajetórias completas com GAE independente por episódio.
- O crescimento ocorre após uma atualização completa. A função inicial é verificada por logits e valores, incluindo estados reais amostrados, e o ambiente e o contador de passos não são reiniciados. O otimizador é reconstruído em função das dimensões.
- A poda populacional emprega ranking de contribuição funcional; a poda manual mantém ranking por norma L2 de entrada. A redução física preserva profundidade, ajusta os tensores dependentes e reinicializa o otimizador. Os modelos congelados permanecem inalterados durante o ajuste fino.
- A comparação manual usa win rate e correção Bonferroni entre matchups; a poda populacional usa empate integral e auditoria pareada conservadora, com referência anterior à poda. A busca sequencial é local. A validação externa não é usada para escolher candidatos.
- Não é possível concluir equivalência universal a partir de um intervalo de confiança finito. Os limiares, larguras e orçamentos são escolhas experimentais, sujeitas a validação empírica.

## Gerenciador de adversários

O cache padrão no Linux é ~/.cache/snake-zoo/repos (ou XDG_CACHE_HOME/snake-zoo/repos). Use NEURAL_SNAKE_OPPONENT_CACHE para alterar o caminho. O gerenciador clona repositórios ausentes e reutiliza os checkouts existentes sem reset ou atualização automática. Registra o commit e os comandos de preparação. A chave das imagens Docker inclui a revisão e o conteúdo da receita; não representa uma cadeia de dependências integralmente fixada.

As receitas estão em [opponent_manager.py](../neural_snake/opponent_manager.py). Compatibilidades locais:

| Adversário | Preparação |
| --- | --- |
| Robosnake | Dockerfile original; ping e coordenadas legadas |
| Snork | Binário nativo de release existente ou cargo build --release --bin server |
| Snek | Dockerfile gerado com DISABLE_BOOTSNAP_COMPILE_CACHE=1 para evitar a falha do cache de instruções do Bootsnap 1.7.5 no Ruby 3.0 |
| Caterpillar | Debian Bookworm, atualização/instalação APT combinadas, CMake em Release, bibliotecas de runtime e checagem de linking; correção pontual de referência inválida ao pescoço em move_comparator.cpp na cópia do container. Os testes originais permanecem ativos |
| Untimely Neglected Wearable / Nessegrev Expert / Poogers | Receitas geradas para Python, Java/Maven e Node, respectivamente |
| Hovering Hobbs / Improbable Irene | Dockerfile original e rotas HTTP próprias |

As correções de compatibilidade são aplicadas ao Dockerfile gerado e, no caso da referência inválida do Caterpillar, ao código copiado dentro da imagem. O checkout persistente não é modificado pelo gerenciador.

Os serviços gerenciados utilizam portas locais escolhidas automaticamente. A API é testada por metadata (ou ping legado) e uma sequência start/move/end no ambiente 15 × 15. Respostas inválidas ou falhas abortam a sessão. Os serviços manuais não são iniciados nem encerrados pelo aplicativo.

A limpeza tenta encerrar partidas mesmo em falhas de start/end, remove containers próprios e volumes anônimos, e encerra processos nativos usando grupos de processos POSIX (taskkill best-effort no Windows). Uma morte abrupta do processo ou falha do daemon pode deixar serviços órfãos. Consulte:

~~~bash
docker info
docker ps --filter name=neural-snake-
~~~

Não remova indiscriminadamente containers ou caches que pertençam a outros projetos. Em caso de falha de compilação, preserve o train.log, verifique o adversário e a etapa que falhou e reutilize os layers existentes quando possível. A preparação dos adversários reservados acontece apenas ao começar a validação; uma falha de dependências nessa etapa pode ocorrer depois de um treinamento longo.

## Persistência e telemetria

O armazenamento temporário da interface não é um backup permanente. Os checkpoints são gravados em arquivos temporários antes da substituição do destino. O salvamento é atômico por arquivo, não uma transação única de toda a população. A recuperação seleciona arquivos completos; no modo populacional, pode selecionar o checkpoint válido com mais passos, registrando sua origem no manifesto. Após uma falha abrupta, membros exportados podem corresponder a instantes diferentes.

O modo CLI individual protege diretórios de saída com checkpoints existentes, recupera o maior checkpoint periódico válido quando não há arquivo final válido e permite retomar a política/otimizador. A sessão populacional exige um novo diretório e não implementa retomada integral.

A UI lê mudanças na telemetria a cada 250 ms. O console lê no máximo 32 KiB por vez e mantém até 240 linhas, com limite adicional de caracteres. O treinador publica os últimos destaques por categoria e por rede, normalmente no máximo uma vez por segundo, com flush nas transições de fase. Não se acumula uma fila de todos os eventos. O histórico completo de treinamento e os relatórios podem crescer no disco; a memória de observações de calibração e os buffers de replay visual são limitados.

As variáveis ppo em population.json e as colunas de history.csv incluem os diagnósticos de otimização. O campo pending_steps contabiliza transições ainda em coleta. Os logs e métricas indicam estado recente; não implicam durabilidade de cada atualização antes de um checkpoint.

## Plano experimental

1. Confirmar invariantes do motor e medir throughput do simulador e consumo de recursos.
2. Comparar treino individual contra baselines aleatórios e congelados, sem concluir força competitiva apenas por vitórias fáceis.
3. Comparar PPO de arquitetura fixa, crescimento adaptativo e alternativas com o mesmo orçamento de transições, várias seeds e adversários reservados.
4. Investigar estagnação considerando recompensa, exploração, plasticidade e métricas do Critic.
5. Comparar ranking por magnitude e por contribuição funcional sob o mesmo protocolo de poda, com referência original imutável e confirmação coletiva independente.
6. Medir parâmetros, latência de inferência unitária, memória e desempenho antes/depois da exportação do Actor no hardware de destino.

O CI é uma proteção contra regressões de implementação, não uma prova de convergência. Os workflows de treino e resize são manuais e limitados; não há reenvio automático de jobs infinitos. Consulte as referências científicas no README.

### Comparação experimental 1×1

O worker experimental mantém ambientes e estados de aleatoriedade independentes, alternando blocos de igual quantidade de transições. A parada manual encerra a rotação completa; em caso de falha externa, permanecem disponíveis os últimos checkpoints válidos, potencialmente de orçamentos distintos. A gravação experimental valida, antes da substituição atômica, a classe do algoritmo, contador de passos e de atualizações, parâmetros, estado do otimizador e inferência determinística após recarregamento. O manifesto de exportação contém SHA-256 e o algoritmo de cada arquivo. O modelo Double DQN possui rede online e rede-alvo, e as contagens de parâmetros da interface referem-se à rede online. O replay persiste na sessão, mas não é incluído no ZIP: os arquivos são utilizáveis em inferência e como adversários congelados, não representam uma retomada integral do experimento. A poda e a retomada PPO não aceitam Double DQN.
