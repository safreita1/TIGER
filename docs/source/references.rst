.. _references:

Bibliography
============

When citing a TIGER experiment, include the software version and the
paper that describes the method. See :doc:`research` for differences
between TIGER and the published algorithms.

For network sources and preprocessing, see the :doc:`dataset catalog <catalog>`. The
:ref:`generator table <choosing-a-generator>` links each model to its
source. The `case study data notes <study-results/sources.txt>`_
record how the Seattle and household inputs were assembled and licensed.

* `Make It or Break It <https://www.andrew.cmu.edu/user/lakoglu/pubs/14-sdm-miobi.pdf>`_
  (Chan, Akoglu and Tong, 2014). See the :ref:`MIOBI comparison <miobi-reproduction>` for the
  planner and historical scoring conventions.
* `Finding the K Shortest Loopless Paths in a Network <https://doi.org/10.1287/mnsc.17.11.712>`_
  (Yen, 1971) and `Path ensembles and a tradeoff between communication
  efficiency and resilience in the human connectome <https://doi.org/10.1007/s00429-016-1238-5>`_
  (Avena-Koenigsberger et al., 2017) provide background on route selection.
  TIGER's pair sampling and normalization are specified in :ref:`alternative-score-api`.

.. raw:: html

   <p>The NetMelt and NetGel implementation follows Tong et al., <a href="https://doi.org/10.1145/2396761.2396795">Gelling, and melting, large graphs by edge manipulation</a> (CIKM 2012).</p>

.. raw:: html

   <p>The following bibliography lists sources cited by the guides and API entries.</p><ol class="refs">
   <li id="ref-barabasi1999emergence">Barabási, A.-L. and Albert, R. (1999). <a href="https://doi.org/10.1126/science.286.5439.509">Emergence of Scaling in Random Networks</a>. <em>Science, 286, 509–512</em>.</li>
   <li id="ref-baras2009efficient">Baras, John S and Hovareshti, Pedram (2009). Efficient and robust communication topologies for distributed decision making in networked systems. <em>Proceedings of the 48th IEEE Conference on Decision and Control (CDC) held jointly with 2009 28th Chinese Control Conference</em>.</li>
   <li id="ref-beygelzimer2005improving">Beygelzimer, Alina and Grinstein, Geoffrey and Linsker, Ralph and Rish, Irina (2005). Improving network robustness by edge modification. <em>Physica A: Statistical Mechanics and its Applications</em>.</li>
   <li id="ref-bharathi2007competitive">Bharathi, Shishir and Kempe, David and Salek, Mahyar (2007). <a href="https://doi.org/10.1007/978-3-540-77105-0_31">Competitive Influence Maximization in Social Networks</a>. <em>Internet and Network Economics, WINE 2007, 306–311</em>.</li>
   <li id="ref-brandes2001faster">Brandes, Ulrik (2001). A faster algorithm for betweenness centrality. <em>Journal of mathematical sociology</em>.</li>
   <li id="ref-chan2014make">Chan, Hau and Akoglu, Leman and Tong, Hanghang (2014). Make it or break it: Manipulating robustness in large networks. <em>Proceedings of the 2014 SIAM International Conference on Data Mining</em>.</li>
   <li id="ref-chan2016optimizing">Chan, Hau and Akoglu, Leman (2016). Optimizing network robustness by edge rewiring: a general framework. <em>Data Mining and Knowledge Discovery</em>.</li>
   <li id="ref-chen2015node">Chen, Chen and Tong, Hanghang and Prakash, B Aditya and Tsourakakis, Charalampos E and Eliassi-Rad, Tina and Faloutsos, Christos and Chau, Duen Horng (2015). Node immunization on large graphs: Theory and algorithms. <em>IEEE Transactions on Knowledge and Data Engineering</em>.</li>
   <li id="ref-chung2002connected">Chung, F. and Lu, L. (2002). <a href="https://doi.org/10.1007/PL00012580">Connected Components in Random Graphs with Given Expected Degree Sequences</a>. <em>Annals of Combinatorics, 6, 125–145</em>.</li>
   <li id="ref-clifford1973model">Clifford, Peter and Sudbury, Aidan (1973). <a href="https://doi.org/10.1093/biomet/60.3.581">A Model for Spatial Conflict</a>. <em>Biometrika, 60(3), 581–588</em>.</li>
   <li id="ref-crucitti2004model"><span id="ref-crucitti"></span>Crucitti, Paolo and Latora, Vito and Marchiori, Massimo (2004). <a href="https://doi.org/10.1103/PhysRevE.69.045104">Model for cascading failures in complex networks</a>. <em>Physical Review E</em>.</li>
   <li id="ref-ellens2011effective">Ellens, Wendy and Spieksma, FM and Van Mieghem, P and Jamakovic, A and Kooij, RE (2011). Effective graph resistance. <em>Linear algebra and its applications</em>.</li>
   <li id="ref-ellens2013graph">Ellens, Wendy and Kooij, Robert E (2013). <a href="https://arxiv.org/abs/1311.5064">Graph measures and network robustness</a>. <em>arXiv preprint arXiv:1311.5064</em>.</li>
   <li id="ref-erdos1959random">Erdős, P. and Rényi, A. (1959). <a href="https://doi.org/10.5486/PMD.1959.6.3-4.12">On random graphs I</a>. <em>Publicationes Mathematicae Debrecen, 6, 290–297</em>.</li>
   <li id="ref-esfahanian2013connectivity">Esfahanian, Abdol-Hossein (2013). Connectivity algorithms. <em>Topics in structural graph theory</em>.</li>
   <li id="ref-estrada2005spectral">Estrada, Ernesto and Rodríguez-Velázquez, Juan A (2005). Spectral measures of bipartivity in complex networks. <em>Physical Review E</em>.</li>
   <li id="ref-estrada2006network">Estrada, Ernesto (2006). Network robustness to targeted attacks. The interplay of expansibility and degree distribution. <em>The European Physical Journal B-Condensed Matter and Complex Systems</em>.</li>
   <li id="ref-fiedler1973algebraic">Fiedler, Miroslav (1973). Algebraic connectivity of graphs. <em>Czechoslovak mathematical journal</em>.</li>
   <li id="ref-freitas2021evaluating">Freitas, Scott and Yang, Diyi and Kumar, Srijan and Tong, Hanghang and Chau, Duen Horng (2021). <a href="https://arxiv.org/abs/2006.05648">Evaluating Graph Vulnerability and Robustness using TIGER</a>. <em>ACM CIKM</em>.</li>
   <li id="ref-freitas2020d2m">Freitas, Scott and Wicker, Andrew and Chau, Duen Horng and Neil, Joshua (2020). <a href="https://arxiv.org/abs/2001.11108">D2M: Dynamic Defense and Modeling of Adversarial Movement in Networks</a>. <em>Proceedings of the 2020 SIAM International Conference on Data Mining</em>.</li>
   <li id="ref-ghosh2008minimizing">Ghosh, Arpita and Boyd, Stephen and Saberi, Amin (2008). Minimizing effective resistance of a graph. <em>SIAM review</em>.</li>
   <li id="ref-gilbert1959random">Gilbert, E. N. (1959). <a href="https://doi.org/10.1214/aoms/1177706098">Random Graphs</a>. <em>The Annals of Mathematical Statistics, 30, 1141–1144</em>.</li>
   <li id="ref-holland1983stochastic">Holland, P. W., Laskey, K. B. and Leinhardt, S. (1983). <a href="https://doi.org/10.1016/0378-8733(83)90021-7">Stochastic blockmodels: First steps</a>. <em>Social Networks, 5, 109–137</em>.</li>
   <li id="ref-holme2002attack">Holme, Petter and Kim, Beom Jun and Yoon, Chang No and Han, Seung Kee (2002). <a href="https://doi.org/10.1103/PhysRevE.65.056109">Attack vulnerability of complex networks</a>. <em>Physical review E</em>.</li>
   <li id="ref-holme2002growing">Holme, P. and Kim, B. J. (2002). <a href="https://doi.org/10.1103/PhysRevE.65.026107">Growing scale-free networks with tunable clustering</a>. <em>Physical Review E, 65, 026107</em>.</li>
   <li id="ref-karrer2011stochastic">Karrer, B. and Newman, M. E. J. (2011). <a href="https://doi.org/10.1103/PhysRevE.83.016107">Stochastic blockmodels and community structure in networks</a>. <em>Physical Review E, 83, 016107</em>.</li>
   <li id="ref-kempe2003maximizing">Kempe, David and Kleinberg, Jon and Tardos, Éva (2003). <a href="https://doi.org/10.1145/956750.956769">Maximizing the Spread of Influence through a Social Network</a>. <em>Proceedings of the Ninth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</em>.</li>
   <li id="ref-kent2015cyber">Kent, Alexander D. (2015). <a href="https://doi.org/10.17021/1179829">Comprehensive, Multi-Source Cyber-Security Events</a>. <em>Los Alamos National Laboratory</em>.</li>
   <li id="ref-kermack1927contribution"><span id="ref-kermack"></span>Kermack, William Ogilvy and McKendrick, Anderson G (1927). <a href="https://doi.org/10.1098/rspa.1927.0118">A contribution to the mathematical theory of epidemics</a>. <em>Proceedings of the royal society of london. Series A, Containing papers of a mathematical and physical character</em>.</li>
   <li id="ref-malliaros2012fast">Malliaros, Fragkiskos D and Megalooikonomou, Vasileios and Faloutsos, Christos (2012). Fast robustness estimation in large social graphs: Communities and anomaly detection. <em>Proceedings of the 2012 SIAM International Conference on Data Mining</em>.</li>
   <li id="ref-maslov2002specificity">Maslov, S. and Sneppen, K. (2002). <a href="https://doi.org/10.1126/science.1065103">Specificity and Stability in Topology of Protein Networks</a>. <em>Science, 296, 910–913</em>.</li>
   <li id="ref-motter2002cascade"><span id="ref-motter"></span>Motter, Adilson E. and Lai, Ying-Cheng (2002). <a href="https://doi.org/10.1103/PhysRevE.66.065102">Cascade-based attacks on complex networks</a>. <em>Physical Review E, 66, 065102</em>.</li>
   <li id="ref-page1999pagerank">Page, Lawrence and Brin, Sergey and Motwani, Rajeev and Winograd, Terry (1999). <a href="https://storm.cis.fordham.edu/~gweiss/selected-papers/classic-pagerank-paper.pdf">The PageRank Citation Ranking: Bringing Order to the Web</a>.</li>
   <li id="ref-penrose2003random">Penrose, M. (2003). <a href="https://doi.org/10.1093/acprof:oso/9780198506263.001.0001">Random Geometric Graphs</a>. <em>Oxford University Press</em>.</li>
   <li id="ref-steger1999generating">Steger, A. and Wormald, N. C. (1999). <a href="https://doi.org/10.1017/S0963548399003867">Generating Random Regular Graphs Quickly</a>. <em>Combinatorics, Probability and Computing, 8, 377–396</em>.</li>
   <li id="ref-tong2010vulnerability">Tong, Hanghang and Prakash, B Aditya and Tsourakakis, Charalampos and Eliassi-Rad, Tina and Faloutsos, Christos and Chau, Duen Horng (2010). <a href="https://doi.org/10.1109/ICDM.2010.54">On the vulnerability of large graphs</a>. <em>2010 IEEE International Conference on Data Mining</em>.</li>
   <li id="ref-tong2012gelling">Tong, Hanghang and Prakash, B Aditya and Eliassi-Rad, Tina and Faloutsos, Michalis and Faloutsos, Christos (2012). Gelling, and melting, large graphs by edge manipulation. <em>Proceedings of the 21st ACM international conference on Information and knowledge management</em>.</li>
   <li id="ref-wang2003epidemic">Wang, Yang and Chakrabarti, Deepayan and Wang, Chenxi and Faloutsos, Christos (2003). Epidemic spreading in real networks: An eigenvalue viewpoint. <em>22nd International Symposium on Reliable Distributed Systems, 2003. Proceedings</em>.</li>
   <li id="ref-watts1998collective">Watts, D. J. and Strogatz, S. H. (1998). <a href="https://doi.org/10.1038/30918">Collective dynamics of ‘small-world’ networks</a>. <em>Nature, 393, 440–442</em>.</li>
   <li id="ref-wei2012analysis"><span id="ref-wei"></span>Wei, D. Q. and Luo, X. S. and Zhang, B. (2012). <a href="https://doi.org/10.1016/j.physa.2011.12.030">Analysis of cascading failure in complex power networks under the load local preferential redistribution rule</a>. <em>Physica A, 391, 2771–2777</em>.</li></ol>
