package in .san.routefinder;

//Import Statements 
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.dataformat.yaml.YAMLFactory;
import com.graphhopper.jackson.Jackson;
import com.fasterxml.jackson.databind.JsonNode;

import com.graphhopper.GraphHopper;
import com.graphhopper.GraphHopperConfig;
import com.graphhopper.GHRequest;
import com.graphhopper.GHResponse;
import com.graphhopper.ResponsePath;

import com.graphhopper.routing.util.EncodingManager;
import com.graphhopper.routing.util.EdgeFilter;

import com.graphhopper.storage.index.LocationIndexTree;
import com.graphhopper.storage.index.LocationIndex;
import com.graphhopper.storage.NodeAccess;
import com.graphhopper.storage.BaseGraph;

import com.graphhopper.util.PointList;
import com.graphhopper.util.shapes.GHPoint;
import com.graphhopper.routing.util.AllEdgesIterator;
import com.graphhopper.util.EdgeIteratorState;

import com.graphhopper.config.Profile;

import org.jgrapht.Graph;
import org.jgrapht.graph.SimpleDirectedWeightedGraph;
import org.jgrapht.alg.shortestpath.DijkstraShortestPath;
import org.jgrapht.graph.DefaultWeightedEdge;

import org.apache.commons.math3.distribution.TDistribution;
import org.apache.commons.math3.stat.descriptive.DescriptiveStatistics;

import java.io.File;
import java.io.InputStream;

import java.util.*;
import java.util.stream.Collectors;
import java.util.List;
import java.util.function.BiFunction;

import java.lang.reflect.Method;
import java.lang.reflect.Field;

/*
 RouteFinder Simulation using the AI Reasoning Algorithms such as
 Case-Based Reasoning (CBR)
 Knowledge Graph Reasoning (KGR)
 Fuzzy Logic Systems (FLS)
 Forward Chaining (FC)
 Backward Chaining (BC)
*/

public class RouteFinder {
  // Path indicates the downloaded location of downloaded OSM PBF File in the System
  static final String OSM_FILE = "data/map.osm.pbf";
  static final String GH_CACHE = "graph-cache";

  static final double DISTANCE_WEIGHT = 1.0;
  static final double TRAFFIC_WEIGHT  = 0.4;
  static final double QUALITY_WEIGHT  = 0.3;
  static final double WEATHER_WEIGHT  = 0.2;

  public static void main(String[] args) throws Exception {

    System.out.println("Checking data/map.osm.pbf on" + new File("data/map.osm.pbf").exists());
    
    System.out.println("-------System is initalising--------");

    System.out.println("-----Import activity kickstarted \n----(this expected to consume more time for the first time execution)...");

    GraphHopperConfig config = pullProfileFromYML();

    GraphHopper hopper = new GraphHopper();
    hopper.init(config);
    hopper.importOrLoad();

    

    //JGraphT subgraph built around two chosen coordinates (nearest nodes

    double srcLat = 13.0852, srcLon = 80.2752; // Chennai Central Railway Station 
    double dstLat = 13.03587, dstLon = 80.15683; // Porur Metro Station

    LocationIndex idx = hopper.getLocationIndex();
    long srcNode = (long) getClosestNodeCompat(idx, srcLat, srcLon);
    long dstNode = (long) getClosestNodeCompat(idx, dstLat, dstLon);

    Graph < Long, RoadEdge > graph = exportLocalSubgraph(hopper, srcLat, srcLon, dstLat, dstLon, 30000);

    System.out.println(
      "Graph vertices = " + graph.vertexSet().size());

    System.out.println(
      "Graph edges = " + graph.edgeSet().size());

    System.out.println(
      "Source degree = " +
      graph.degreeOf(srcNode));

    System.out.println(
      "Target degree = " +
      graph.degreeOf(dstNode));

    DijkstraShortestPath < Long, RoadEdge > test =
      new DijkstraShortestPath < > (graph);

    System.out.println(
      test.getPath(srcNode, dstNode));
    // Real-time feed simulator
    RealTimeFeed feed = new RealTimeFeed();

    // Algorithms
    List < RouteAlgorithm > algos = Arrays.asList(
      new CaseBasedReasoning(),
      new KnowledgeGraphReasoner(),
      new FuzzyReasoner(),
      new ForwardChainingReasoner(),
      new BackwardChainingReasoner()
    );

    System.out.println("Running evaluation (K-fold simulated runs)...");
    Evaluator evaluator = new Evaluator(graph, algos, feed, hopper);
    System.out.println("srcLong=" + srcNode + " dstLong=" + dstNode);
    EvaluationSummary summary = evaluator.runEvaluation(
      srcLat,
      srcLon,
      dstLat,
      dstLon,
      srcNode,
      dstNode,
      10);

    // 10 repeats
    System.out.println(
    "\nRoute Cost Formula Used:"
);

System.out.println(
    "Cost = "
    + DISTANCE_WEIGHT
    + "*Distance + "
    + TRAFFIC_WEIGHT
    + "*Traffic + "
    + QUALITY_WEIGHT
    + "*QualityPenalty + "
    + WEATHER_WEIGHT
    + "*WeatherPenalty"
);

    System.out.println("\n=== Algorithm Performance Summary ===");

    for (AlgoStats s: summary.map.values()) {
      System.out.printf("DEBUG %s: feasible=%d costN=%d optimal=%d tp=%d fp=%d fn=%d\n",
        s.name, s.feasibleCount, (int) s.costStats.getN(), s.optimalCount, s.tp, s.fp, s.fn);
    }

    summary.printTable(graph);

    hopper.close();
  }

  static GraphHopperConfig pullProfileFromYML() {
    try{
        //Checking the graphhopper.yml file is available or not
    InputStream is = RouteFinder.class.getResourceAsStream("/graphhopper.yml");
    System.out.println("graphhopper.yml on classpath? " + (is != null));
    if (is != null) is.close();

    /* Pulling the profile from yml file and assigning it to GraphHopper 
    as Profile class is not available from Graphhopper version 9.0 onwards */

    InputStream newIS = RouteFinder.class.getResourceAsStream("/graphhopper.yml");
    
   
    ObjectMapper mapper = new ObjectMapper(new YAMLFactory());
    Jackson.initObjectMapper(mapper);
    JsonNode root = mapper.readTree(newIS);
    // either the config is under "graphhopper" root:
    JsonNode cfgNode = root.has("graphhopper") ? root.get("graphhopper") : root;
    if (cfgNode == null || cfgNode.isMissingNode())
      throw new RuntimeException("graphhopper node missing in YAML");
    GraphHopperConfig config = mapper.treeToValue(cfgNode, GraphHopperConfig.class);

    // optional overrides
    config.putObject("graph.location", GH_CACHE);
    config.putObject("datareader.file", OSM_FILE);
    if (newIS != null) newIS.close();
    return config; 
  }catch(Exception exception){
    return null;

  }

  }

  static double computePathCost( List < RoadEdge > edges,Snapshot snap) {
    double total = 0.0;

    for (RoadEdge e: edges) {
      total += routeCost(
        e,
        snap);
    }

    return total;
  }

  public static int getClosestNodeCompat(LocationIndex locationIndex, double lat, double lon) {
    Object qr = locationIndex.findClosest(lat, lon, EdgeFilter.ALL_EDGES);
    if (qr == null) throw new IllegalStateException("findClosest returned null");

    // Try common method name(s)
    String[] candidates = {
      "getClosestNode",
      "getClosestEdge",
      "getClosest",
      "getSnappedNode"
    };
    for (String name: candidates) {
      try {
        Method m = qr.getClass().getMethod(name);
        Object res = m.invoke(qr);
        if (res instanceof Number) return ((Number) res).intValue();
        if (res instanceof Integer) return (Integer) res;
        // If method returns an object containing node id, handle here (optional)
      } catch (NoSuchMethodException ignored) {
        // try next candidate
      } catch (Exception e) {
        throw new RuntimeException("Error invoking " + name + " on " + qr.getClass(), e);
      }
    }

    // Fallback: try a field named "closestNode"
    try {
      java.lang.reflect.Field f = qr.getClass().getField("closestNode");
      Object val = f.get(qr);
      if (val instanceof Number) return ((Number) val).intValue();
    } catch (Exception ignored) {}

    throw new IllegalStateException("Could not extract closest node from " + qr.getClass());
  }

  private static double haversine(double lat1, double lon1,double lat2,double lon2) {

    final double R = 6371000.0;

    double dLat =
      Math.toRadians(lat2 - lat1);

    double dLon =
      Math.toRadians(lon2 - lon1);

    double a =
      Math.sin(dLat / 2) * Math.sin(dLat / 2) +
      Math.cos(Math.toRadians(lat1)) *
      Math.cos(Math.toRadians(lat2)) *
      Math.sin(dLon / 2) *
      Math.sin(dLon / 2);

    return R * 2 * Math.atan2(
      Math.sqrt(a),
      Math.sqrt(1 - a));
  }

  // Export a radius-limited subgraph around source/dest: iterates GraphHopper bounding box and converts edges.
  static Graph < Long, RoadEdge > exportLocalSubgraph(GraphHopper hopper,double sLat, double sLon,double dLat, double dLon,double radiusMeters) {
    Graph < Long, RoadEdge > g = new SimpleDirectedWeightedGraph < > (
      RoadEdge.class);

    BaseGraph ghs = hopper.getBaseGraph();
    NodeAccess na = ghs.getNodeAccess();

    // Use your compatibility helper to get nearest GH node ids (no QueryResult)
    LocationIndex idx = hopper.getLocationIndex();
    int srcGh = getClosestNodeCompat(idx, sLat, sLon);
    int dstGh = getClosestNodeCompat(idx, dLat, dLon);

    // midpoint used as simple center for radius filtering
    double midLat = (sLat + dLat) / 2.0;
    double midLon = (sLon + dLon) / 2.0;

    // simple haversine-based approx distance to midpoint (meters)
    BiFunction < Double, Double, Double > approxDistMeter = (lat, lon) -> {
      double R = 6371000.0;
      double dLatRad = Math.toRadians(lat - midLat);
      double dLonRad = Math.toRadians(lon - midLon);
      double a = Math.sin(dLatRad / 2) * Math.sin(dLatRad / 2) +
      Math.cos(Math.toRadians(midLat)) * Math.cos(Math.toRadians(lat)) *
      Math.sin(dLonRad / 2) * Math.sin(dLonRad / 2);
      return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
    };

    // iterate all edges in GH storage and add those whose endpoints are within radiusMeters
    AllEdgesIterator it = ghs.getAllEdges();
    Random rnd = new Random(123);
    for (; it.next();) {
      int base = it.getBaseNode();
      int adj = it.getAdjNode();
      double baseLat = na.getLat(base), baseLon = na.getLon(base);
      double adjLat = na.getLat(adj), adjLon = na.getLon(adj);

      double distBase = approxDistMeter.apply(baseLat, baseLon);
      double distAdj = approxDistMeter.apply(adjLat, adjLon);
      double routeDistance = haversine(sLat, sLon, dLat, dLon);
      double effectiveRadius = routeDistance * 1.5;

      if (distBase <= effectiveRadius || distAdj <= effectiveRadius) {
        Long vBase = Long.valueOf(base);
        Long vAdj = Long.valueOf(adj);
        if (!g.containsVertex(vBase)) g.addVertex(vBase);
        if (!g.containsVertex(vAdj)) g.addVertex(vAdj);

        double edgeDist = it.getDistance(); // meters
        String roadName = it.getName();



        double quality =
          0.4 + rnd.nextDouble() * 0.6;

        RoadEdge fwd =
          new RoadEdge(vBase, vAdj, edgeDist, quality);

        g.addEdge(vBase, vAdj, fwd);
        g.setEdgeWeight(fwd, edgeDist);

        RoadEdge rev =
          new RoadEdge(vAdj, vBase, edgeDist, quality);

        g.addEdge(vAdj, vBase, rev);
        g.setEdgeWeight(rev, edgeDist);
        String roadClass;

        if (edgeDist > 200) {
          roadClass = "motorway";
        } else if (edgeDist > 100) {
          roadClass = "trunk";
        } else {
          roadClass = "residential";
        }

        fwd.tags.put(
          "road_class",
          roadClass);

        rev.tags.put(
          "road_class",
          roadClass);
        if(roadName != null
   &&
   !roadName.trim().isEmpty())
{
    
    fwd.tags.put(
    "road_name",
    roadName);
    rev.tags.put(
    "road_name",
    roadName);
}
else
{
   
fwd.tags.put(
    "road_name",
    roadClass);
    rev.tags.put(
    "road_name",
    roadClass);
   
}

      }
    }

    // ensure the exact src/dst nodes are present
    if (!g.containsVertex(Long.valueOf(srcGh))) g.addVertex(Long.valueOf(srcGh));
    if (!g.containsVertex(Long.valueOf(dstGh))) g.addVertex(Long.valueOf(dstGh));

    return g;
  }

  

  static class Snapshot {
    double trafficMultiplier = 1.0; // multiplies travel time
    double rainSeverity = 0.0; // 0..1
    Map < RoadEdge, Double > edgeSlowdown = new HashMap < > (); // per-edge slowdown factor

    // return true if this edge is usable in this snapshot
    public boolean isEdgeEnabled(RoadEdge e) {
      // treat absent entry as enabled; a value of Double.POSITIVE_INFINITY means edge is disabled
      Double v = edgeSlowdown.get(e);
      return v == null || !v.isInfinite();
    }

    // optional: compute effective weight for an edge given the base graph weight
    public double effectiveWeight(RoadEdge e, double baseWeight) {
      Double slowdown = edgeSlowdown.getOrDefault(e, 0.0);
      if (slowdown.isInfinite()) return Double.POSITIVE_INFINITY;
      // example: baseWeight*(1 + slowdown) then scale by traffic multiplier
      return baseWeight * (1.0 + slowdown) * trafficMultiplier;
    }
  }

  static class RealTimeFeed {
    Random rnd = new Random(123);
    Snapshot getSnapshot() {
      Snapshot s = new Snapshot();
      s.trafficMultiplier = 1.0 + rnd.nextDouble() * 0.8; // 1.0..1.8
      s.rainSeverity = rnd.nextDouble() * 0.6;
      return s;
    }
  }

  static class RouteRequest {
    Graph < Long, RoadEdge > graph;
    long source, target;
    Snapshot snapshot;
    RouteRequest(Graph < Long, RoadEdge > g, long s, long t, Snapshot snap) {
      graph = g;
      source = s;
      target = t;
      snapshot = snap;
    }
  }

  static class RouteResult {
    List < Long > path = new ArrayList < > ();
    double cost;
    Map < String, Object > meta = new HashMap < > ();
  }

  // Algorithm interface
  interface RouteAlgorithm {
    RouteResult computeRoute(RouteRequest req);
    String name();
  }

  static class HistoricalCase {
    double trafficLevel;
    double rainLevel;
    double preferredQuality;
    double preferredDistanceWeight;

    double preferredTrafficWeight;

    HistoricalCase(
      double trafficLevel,
      double rainLevel,
      double preferredQuality,
      double preferredDistanceWeight,
      double preferredTrafficWeight
    ) {
      this.trafficLevel =
        trafficLevel;

      this.rainLevel =
        rainLevel;

      this.preferredQuality =
        preferredQuality;

      this.preferredDistanceWeight = preferredDistanceWeight;

      this.preferredTrafficWeight = preferredTrafficWeight;
    }
  }

  static class CaseMatch {
    HistoricalCase matchedCase;

    double similarity;
    int caseIndex;
  }

  // Implementations (functional but simplified for simulation)
  static class CaseBasedReasoning implements RouteAlgorithm {
    // In full impl store historic cases. Here we simulate: pick shortest-distance path if similar weather found in case base
    List < HistoricalCase > caseBase =
      Arrays.asList(

        new HistoricalCase(
          1.1,
          0.1,
          0.5,
          0.8,
          0.2),

        new HistoricalCase(
          1.5,
          0.5,
          0.8,
          0.5,
          0.5),

        new HistoricalCase(
          1.7,
          0.6,
          0.9,
          0.3,
          0.7)
      );

    public RouteResult computeRoute(RouteRequest req) {
      RouteResult r = new RouteResult();
      // Use Dijkstra by distance (JGraphT) as a simple case retrieval baseline
      try {
        CaseMatch match =
          retrieveSimilarHistoricalCase(
            req);

        HistoricalCase c =
          match.matchedCase;

        if (c == null) {
          r.cost =
            Double.POSITIVE_INFINITY;

          r.meta.put(
            "method",
            "CBR-no-case");

          return r;
        }

        r.meta.put(
          "caseIndex",
          match.caseIndex);

        r.meta.put(
          "selectedTraffic",
          c.trafficLevel);

        r.meta.put(
          "selectedRain",
          c.rainLevel);

        r.meta.put(
          "preferredQuality",
          c.preferredQuality);

        r.meta.put(
          "distanceWeight",
          c.preferredDistanceWeight);

        r.meta.put(
          "trafficWeight",
          c.preferredTrafficWeight);

        r.meta.put(
          "similarity",
          String.format(
            "%.3f",
            match.similarity));

        r.meta.put(
          "casePreferenceDistance",
          c.preferredDistanceWeight);

        r.meta.put(
          "casePreferenceTraffic",
          c.preferredTrafficWeight);

        applyUniversalWeights(
          req.graph,
          req.snapshot);

        adaptGraphUsingCase(
          req,
          c);
        DijkstraShortestPath < Long, RoadEdge > dj = new DijkstraShortestPath < > (req.graph);
        var path = dj.getPath(req.source, req.target);
        if (path != null) {
          r.path = path.getVertexList();
          r.cost = path.getWeight();

          r.meta.put(
            "method",
            "CBR");

        } else {
          r.cost = Double.POSITIVE_INFINITY;
          r.meta.put("method", "CBR-fail");
        }
      } catch (Exception ex) {
        r.cost = Double.POSITIVE_INFINITY;
        r.meta.put(
          "method",
          "CBR-exception");

        r.meta.put(
          "error",
          ex.getMessage());
      }
      return r;
    }
    public String name() {
      return "Case-Based Reasoning";
    }
    private CaseMatch
    retrieveSimilarHistoricalCase(
      RouteRequest req) {
      HistoricalCase best = null;

      double bestSimilarity =
        Double.NEGATIVE_INFINITY;

      int matchedCaseIndex = 0;

      int index = 0;

      for (HistoricalCase c: caseBase) {
        double trafficDiff =
          Math.abs(
            c.trafficLevel -
            req.snapshot.trafficMultiplier);

        double rainDiff =
          Math.abs(
            c.rainLevel -
            req.snapshot.rainSeverity);

        double similarity =
          1.0 /
          (1.0 +
            trafficDiff +
            rainDiff);

        if (similarity > bestSimilarity) {
          bestSimilarity =
            similarity;

          best =
            c;

          matchedCaseIndex = index;

        }
        index++;
      }

      CaseMatch result =
        new CaseMatch();

      result.matchedCase =
        best;

      result.similarity =
        bestSimilarity;

      result.caseIndex = matchedCaseIndex;

      return result;
    }

    private void adaptGraphUsingCase(
      RouteRequest req,
      HistoricalCase c) {
      for (RoadEdge e:
        req.graph.edgeSet()) {
        double weight =
          req.graph.getEdgeWeight(e);

        double adaptationFactor = 1.0;

        adaptationFactor *=
          c.preferredDistanceWeight;

        adaptationFactor *=
          (
            1.0 +
            (
              req.snapshot.trafficMultiplier -
              1.0
            ) *
            c.preferredTrafficWeight
          );

        if (e.quality >= c.preferredQuality) {
          adaptationFactor *= 0.85;
        } else {
          adaptationFactor *= 1.15;
        }

        req.graph.setEdgeWeight(
          e,
          weight * adaptationFactor);
      }
    }
  }

  static class KnowledgeGraphReasoner implements RouteAlgorithm {
    // Simulate semantic reasoning: prefer higher-quality roads, penalize low-quality

    @Override
    public RouteResult computeRoute(
      RouteRequest req) {
      RouteResult r =
        new RouteResult();

      applyUniversalWeights(
        req.graph,
        req.snapshot);

      Set < String > preferred =
        inferPreferredRoads(req);

      adaptGraphUsingKnowledge(
        req,
        preferred);

      DijkstraShortestPath < Long, RoadEdge >
        dj =
        new DijkstraShortestPath < > (
          req.graph);

      var path =
        dj.getPath(
          req.source,
          req.target);

      if (path == null) {
        r.cost =
          Double.POSITIVE_INFINITY;

        return r;
      }

      r.path =
        path.getVertexList();

      r.cost =
        computePathCost(
          path.getEdgeList(),
          req.snapshot);

      r.meta.put(
        "method",
        "KnowledgeGraph");

      return r;
    }

    public String name() {
      return "Knowledge Graph";
    }

    private void adaptGraphUsingKnowledge(
      RouteRequest req,
      Set < String > preferred) {
      for (RoadEdge e:
        req.graph.edgeSet()) {
        double weight =
          req.graph.getEdgeWeight(e);

        String roadClass =
          e.tags.getOrDefault(
            "road_class",
            "unknown");

        if (preferred.contains(roadClass)) {
          weight *= 0.85;
        } else if (
          preferred.contains("high_quality") &&
          e.quality > 0.8
        ) {
          weight *= 0.85;
        }

        req.graph.setEdgeWeight(
          e,
          weight);
      }
    }

    private Set < String > inferPreferredRoads(
      RouteRequest req) {
      Set < String > preferred =
        new HashSet < > ();

      if (req.snapshot.trafficMultiplier > 1.4) {
        preferred.add("motorway");
        preferred.add("trunk");
      }

      if (req.snapshot.rainSeverity > 0.4) {
        preferred.add("high_quality");
      }

      return preferred;
    }
  }

  static class FuzzyReasoner implements RouteAlgorithm {
    // Combine distance/time/quality/weather using fuzzy membership, output weighted cost

    @Override
    public RouteResult computeRoute(
      RouteRequest req) {
      RouteResult r =
        new RouteResult();

      try {
        applyUniversalWeights(
          req.graph,
          req.snapshot);

        adaptGraphUsingFuzzy(
          req);

        DijkstraShortestPath <
          Long,
          RoadEdge > dj =
          new DijkstraShortestPath < > (
            req.graph);

        var path =
          dj.getPath(
            req.source,
            req.target);

        if (path == null) {
          r.cost =
            Double.POSITIVE_INFINITY;

          r.meta.put(
            "method",
            "Fuzzy-fail");

          return r;
        }

        r.path =
          path.getVertexList();

        r.cost = path.getWeight();
        r.meta.put(
          "method",
          "Fuzzy");

        r.meta.put(
          "trafficHigh",
          trafficHigh(
            req.snapshot));

        r.meta.put(
          "rainSeverity",
          req.snapshot.rainSeverity);

        return r;
      } catch (Exception ex) {
        r.cost =
          Double.POSITIVE_INFINITY;

        return r;
      }
    }

    @Override
    public String name() {
      return "Fuzzy Logic";
    }

    private double trafficHigh(
      Snapshot snap) {
      return Math.min(
        1.0,
        Math.max(
          0,
          (snap.trafficMultiplier - 1.0) /
          0.8));
    }

    private double calculateRoadPreference(
      RoadEdge e,
      Snapshot snap) {
      double trafficHigh =
        trafficHigh(snap);

      double rainHigh =
        snap.rainSeverity;

      return
      1.0
        -
        (
          0.6 * trafficHigh +
          0.4 * rainHigh
        ) *
        (1.0 - e.quality);
    }

    private void adaptGraphUsingFuzzy(
      RouteRequest req) {
      for (RoadEdge e:
        req.graph.edgeSet()) {
        double preference =
          calculateRoadPreference(
            e,
            req.snapshot);

        req.graph.setEdgeWeight(
          e,
          req.graph.getEdgeWeight(e) /
          preference);
      }
    }

  }

  static class ForwardChainingReasoner implements RouteAlgorithm {
    // Rules: if any edge near source has incident -> avoid; if traffic>1.4 prefer higher-quality roads
    @Override
    public RouteResult computeRoute(
      RouteRequest req) {
      RouteResult r =
        new RouteResult();

      try {
        applyUniversalWeights(
          req.graph,
          req.snapshot);

        Set < String > conclusions =
          new HashSet < > ();

        conclusions = applyProductionRules(
          req);

        adaptGraphUsingRules(
          req, conclusions);

        DijkstraShortestPath <
          Long,
          RoadEdge > dj =
          new DijkstraShortestPath < > (
            req.graph);

        var path =
          dj.getPath(
            req.source,
            req.target);

        if (path == null) {
          r.cost =
            Double.POSITIVE_INFINITY;

          r.meta.put(
            "method",
            "Forward-fail");

          return r;
        }

        r.path =
          path.getVertexList();

        r.cost = path.getWeight();
        r.meta.put(
          "method",
          "Forward Chaining");

        return r;
      } catch (Exception ex) {
        r.cost =
          Double.POSITIVE_INFINITY;

        return r;
      }
    }
    public String name() {
      return "Forward Chaining";
    }

    private Set < String > applyProductionRules(
      RouteRequest req) {
      Set < String > conclusions =
        new HashSet < > ();

      if (req.snapshot.trafficMultiplier > 1.4) {
        conclusions.add(
          "avoid_residential");
      }

      if (req.snapshot.rainSeverity > 0.4) {
        conclusions.add(
          "prefer_quality");
      }

      return conclusions;
    }

    private void adaptGraphUsingRules(
      RouteRequest req,
      Set < String > conclusions) {
      for (RoadEdge e:
        req.graph.edgeSet()) {
        double weight =
          req.graph.getEdgeWeight(e);

        String roadClass =
          e.tags.getOrDefault(
            "road_class",
            "");

        if (conclusions.contains(
            "avoid_residential") &&
          roadClass.equals(
            "residential")) {
          weight *= 1.4;
        }

        if (conclusions.contains(
            "prefer_quality") &&
          e.quality > 0.8) {
          weight *= 0.85;
        }

        req.graph.setEdgeWeight(
          e,
          weight);
      }
    }

  }

  static class BackwardChainingReasoner implements RouteAlgorithm {
    // Backward: start from goal, prefer predecessor edges that satisfy preconditions (quality>threshold)
    @Override
    public RouteResult computeRoute(
      RouteRequest req) {
      RouteResult r =
        new RouteResult();

      try {
        applyUniversalWeights(
          req.graph,
          req.snapshot);

        String goal =
          determineGoal(
            req.snapshot);

        adaptGraphUsingGoal(
          req, goal);
        r.meta.put(
          "goal",
          goal);

        DijkstraShortestPath <
          Long,
          RoadEdge > dj =
          new DijkstraShortestPath < > (
            req.graph);

        var path =
          dj.getPath(
            req.source,
            req.target);

        if (path == null) {
          r.cost =
            Double.POSITIVE_INFINITY;

          r.meta.put(
            "method",
            "Backward-fail");

          return r;
        }

        r.path =
          path.getVertexList();

        r.cost = path.getWeight();
        r.meta.put(
          "method",
          "Backward Chaining");

        return r;
      } catch (Exception ex) {
        r.cost =
          Double.POSITIVE_INFINITY;

        return r;
      }
    }
    public String name() {
      return "Backward Chaining";
    }

    private double goalDrivenInference(
      RoadEdge e,
      Snapshot snap,
      String goal) {
      double score = 0.0;

      if ("SAFE_ROUTE".equals(goal)) {
        score =
          e.quality;
      } else if ("FAST_ROUTE".equals(goal)) {
        score =
          (
            e.quality +
            (1.0 / snap.trafficMultiplier)
          ) /
          2.0;
      } else {
        score =
          (
            e.quality +
            (1.0 /
              snap.trafficMultiplier)
          ) /
          2.0;
      }

      return score;
    }

    private void adaptGraphUsingGoal(
      RouteRequest req,
      String goal) {
      for (RoadEdge e:
        req.graph.edgeSet()) {
        double score =
          goalDrivenInference(
            e,
            req.snapshot,
            goal);

        double factor =
          1.2 - (score * 0.2);

        req.graph.setEdgeWeight(
          e,
          req.graph.getEdgeWeight(e) *
          factor);
      }
    }

    private String determineGoal(
      Snapshot snap) {
      if (snap.rainSeverity > 0.5)
        return "SAFE_ROUTE";

      if (snap.trafficMultiplier > 1.5)
        return "FAST_ROUTE";

      return "BALANCED_ROUTE";
    }

  }

  // Utility: average quality over graph edges
  static double averageQuality(RouteRequest req) {
    double s = 0;
    int n = 0;
    for (RoadEdge e: req.graph.edgeSet()) {
      s += e.quality;
      n++;
    }
    return n == 0 ? 1.0 : (s / n);
  }

  static double routeCost(RoadEdge e,Snapshot snap) {
    double distanceCost =
      e.distance;

    double trafficCost =
      e.distance *
      (snap.trafficMultiplier - 1.0);

    double qualityPenalty =
      e.distance *
      (1.0 - e.quality);

    double weatherPenalty =
      e.distance *
      snap.rainSeverity;

    return
    DISTANCE_WEIGHT * distanceCost +
      TRAFFIC_WEIGHT * trafficCost +
      QUALITY_WEIGHT * qualityPenalty +
      WEATHER_WEIGHT * weatherPenalty;
  }

  static void applyUniversalWeights(
    Graph < Long, RoadEdge > g,
    Snapshot snap) {
    for (RoadEdge e: g.edgeSet()) {
      g.setEdgeWeight(
        e,
        routeCost(
          e,
          snap));
    }
  }

  // Domain classes
  
  static class RoadEdge extends DefaultWeightedEdge
{
    long from;
    long to;

    double distance;

    double quality;

    double baseTime;

    String roadName =
        "Unknown Road";

    Map<String,String> tags =
        new HashMap<>();

    RoadEdge(
        long f,
        long t,
        double dist,
        double quality)
    {
        this.from = f;
        this.to = t;
        this.distance = dist;
        this.quality = quality;

        this.baseTime =
            dist / 13.9;
    }
}

  // Evaluator and summary
  static class Evaluator {
    Graph < Long, RoadEdge > graph;
    List < RouteAlgorithm > algos;
    RealTimeFeed feed;
    GraphHopper hopper;

    Evaluator(
      Graph < Long, RoadEdge > g,
      List < RouteAlgorithm > algos,
      RealTimeFeed feed,
      GraphHopper hopper) {
      this.graph = g;
      this.algos = algos;
      this.feed = feed;
      this.hopper = hopper;
    }

    static Graph < Long, RoadEdge >
      cloneGraph(Graph < Long, RoadEdge > original) {
        Graph < Long, RoadEdge > copy =
          new SimpleDirectedWeightedGraph < > (
            RoadEdge.class);

        for (Long v: original.vertexSet()) {
          copy.addVertex(v);
        }

        for (RoadEdge e: original.edgeSet()) {
          Long src =
            original.getEdgeSource(e);

          Long dst =
            original.getEdgeTarget(e);

          RoadEdge ne =
            new RoadEdge(
              e.from,
              e.to,
              e.distance,
              e.quality
            );

          ne.tags.putAll(e.tags);
          copy.addEdge(src, dst, ne);

          copy.setEdgeWeight(
            ne,
            original.getEdgeWeight(e)
          );
        }

        return copy;
      }

    // Run repeated experiments, compute metrics. For true labels we use synthetic "optimal" = minimal true cost by brute force using composite metric we define.
    EvaluationSummary runEvaluation(
      double srcLat,
      double srcLon,
      double dstLat,
      double dstLon,
      long sourceNodeId,
      long targetNodeId,
      int repeats) 
    {

      EvaluationSummary summary = new EvaluationSummary();
      for (RouteAlgorithm algo: algos) {
        summary.addAlgo(algo.name());
      }

      for (int i = 0; i < repeats; i++) {
        Snapshot snap = feed.getSnapshot();
        Long sId = Long.valueOf(sourceNodeId);
        Long tId = Long.valueOf(targetNodeId);

        // Build snapshot graph: apply per-edge slowdown but NOT the global trafficMultiplier here
        Graph < Long, RoadEdge > gSnap = new SimpleDirectedWeightedGraph < > (RoadEdge.class);
        for (Long v: graph.vertexSet()) gSnap.addVertex(v);

        int addedEdges = 0;
        for (RoadEdge e: graph.edgeSet()) {
          if (!snap.isEdgeEnabled(e)) continue;
          Long u = graph.getEdgeSource(e);
          Long v = graph.getEdgeTarget(e);
          // add the original edge object into the snapshot graph
          boolean added =
            gSnap.addEdge(u, v, e);

          if (added) {
            double baseWeight =
              graph.getEdgeWeight(e);

            double slowdown =
              snap.edgeSlowdown
              .getOrDefault(e, 0.0);

            double edgeWeight =
              baseWeight * (1.0 + slowdown);

            gSnap.setEdgeWeight(
              e,
              edgeWeight);

            addedEdges++;
          }
        }

        // DEBUG snapshot graph
        System.out.println("DEBUG gSnap: V=" + gSnap.vertexSet().size() + " E=" + gSnap.edgeSet().size() + " addedEdges=" + addedEdges);
        System.out.println("DEBUG deg(sId)=" + gSnap.degreeOf(sId) + " out=" + gSnap.outgoingEdgesOf(sId).size() + " in=" + gSnap.incomingEdgesOf(sId).size());
        System.out.println("DEBUG deg(tId)=" + gSnap.degreeOf(tId) + " out=" + gSnap.outgoingEdgesOf(tId).size() + " in=" + gSnap.incomingEdgesOf(tId).size());
        System.out.println("DEBUG original deg(sId)=" + graph.degreeOf(sId) + " outgoing(original)=" +
          graph.outgoingEdgesOf(sId).stream().limit(5).collect(Collectors.toList()));

        // quick vertex/degree checks on snapshot graph
        try {
          if (!gSnap.containsVertex(sId) || !gSnap.containsVertex(tId) ||
            gSnap.edgesOf(sId).isEmpty() || gSnap.edgesOf(tId).isEmpty()) {
            summary.recordInfeasibleAllAlgorithms();
            continue;
          }
        } catch (Exception ex) {
          System.out.println("DEBUG edgesOf check failed: " + ex);
          summary.recordInfeasibleAllAlgorithms();
          continue;
        }

        // Compute oracle on snapshot graph; multiply by global trafficMultiplier once
        /*DijkstraShortestPath<Long, RoadEdge> dj = new DijkstraShortestPath<>(gSnap);
        var oraclePath = dj.getPath(sId, tId);
        System.out.println("DEBUG oraclePath=" + oraclePath);
        if (oraclePath == null) {
            System.out.println("DEBUG oraclePath NULL: deg(s)=" + gSnap.degreeOf(sId) + " deg(t)=" + gSnap.degreeOf(tId)
                + " V=" + gSnap.vertexSet().size() + " E=" + gSnap.edgeSet().size());
            summary.recordInfeasibleAllAlgorithms();
            continue;
        }
        // oraclePath.getWeight() is the sum of edgeWeight (which already include per-edge slowdown but NOT trafficMultiplier)
        double oracleCost = oraclePath.getWeight() * snap.trafficMultiplier;
        System.out.println("DEBUG oracleCost=" + oracleCost + " oracleVertices=" + oraclePath.getVertexList().size());
    */

        Graph < Long, RoadEdge > oracleGraph =
          cloneGraph(gSnap); // applyUniversalWeights(). changes edge weights. Oracle must not modify the graph used by algorithms.

        double oracleCost =
          getOracleCost(
            oracleGraph,
            sId,
            tId,
            snap);

        System.out.println(
          "\n=== ORACLE ROUTE ===");

        // Create request using snapshot graph
        RouteRequest req = new RouteRequest(gSnap, sId, tId, snap);

        final boolean DEBUG = true;
        System.out.println("DEBUG algos.size=" + algos.size());
        if (algos.isEmpty()) {
          summary.recordInfeasibleAllAlgorithms();
          continue;
        }

        System.out.println("DEBUG SingleAlgoBefore: " + algos.get(0).name());
        RouteResult r0 = algos.get(0).computeRoute(req);
        System.out.println("DEBUG SingleAlgo result: rr==null? " + (r0 == null) + " cost=" + (r0 == null ? "null" : r0.cost) + " path=" + (r0 == null ? "null" : r0.path));

        for (RouteAlgorithm algo: algos) {
          Graph < Long, RoadEdge > freshGraph = cloneGraph(gSnap);

          RouteRequest algoReq =
            new RouteRequest(
              freshGraph,
              sId,
              tId,
              snap);

          RouteResult rr =
    algo.computeRoute(algoReq);

printRouteSummary(
    algo.name(),
    rr.path,
    freshGraph);

System.out.println(
    algo.name()
    + " cost="
    + rr.cost
    + " pathSize="
    + rr.path.size());
          System.out.println(
            algo.name() +
            " method=" +
            rr.meta
          );
          boolean feasible = rr != null && Double.isFinite(rr.cost);
          AlgoStats stats =
    summary.map.get(
        algo.name());

if(feasible &&
   rr.cost < stats.bestCost)
{
    stats.bestCost =
        rr.cost;

    stats.bestRoute =
        new ArrayList<>(
            rr.path);
}
          boolean optimal = feasible && rr.cost <= oracleCost * 1.001;
          boolean predictedRelevant = feasible && rr.cost <= oracleCost * 1.2;
          boolean actuallyRelevant = true;

          if (DEBUG) {
            System.out.println(String.format("ALGO=%s rr.cost=%s feasible=%b optimal=%b predRel=%b path=%s",
              algo.name(), rr == null ? "null" : rr.cost, feasible, optimal, predictedRelevant, rr == null ? "null" : rr.path));
          }

          summary.record(algo.name(), rr == null ? Double.NaN : rr.cost, optimal, feasible, predictedRelevant, actuallyRelevant);
         
if(stats != null
   && rr != null
   && rr.path != null)
{
    stats.bestRoute =
        new ArrayList<>(
            rr.path);
}
        }
      }

      summary.computeFinalStats(repeats);
      return summary;
    }

 static void printRouteSummary(
    String algoName,
    List<Long> route,
    Graph<Long,RoadEdge> graph)
{
    if(route == null || route.size() < 2)
    {
        System.out.println(
            "\n" + algoName +
            " : No route found");

        return;
    }

    double totalDistance = 0.0;

    LinkedHashSet<String> roads =
        new LinkedHashSet<>();

    for(int i = 0;
        i < route.size() - 1;
        i++)
    {
        RoadEdge e =
            graph.getEdge(
                route.get(i),
                route.get(i + 1));

        if(e != null)
        {
            totalDistance +=
                e.distance;

            if(e.roadName != null
               &&
               !e.roadName.isBlank())
            {
                roads.add(
                    e.roadName);
            }
        }
    }

    System.out.println(
        "\n================================================");

    System.out.println(
        "Algorithm : "
        + algoName);

    System.out.printf(
        "Distance  : %.2f km%n",
        totalDistance / 1000.0);

    System.out.println(
        "\nRoad Sequence:");

    int roadIndex = 1;

    for(String road : roads)
    {
        System.out.println(
            roadIndex++
            + ". "
            + road);
    }

    System.out.println(
        "\nRaw Node Sequence:");

    for(int i = 0;
        i < route.size();
        i++)
    {
        System.out.print(
            route.get(i));

        if(i < route.size() - 1)
        {
            System.out.print(
                " -> ");
        }
    }

    System.out.println();

    System.out.println(
        "================================================");
}

    private double getOracleCost(
      Graph < Long, RoadEdge > g,
      long source,
      long target,
      Snapshot snap) {
      applyUniversalWeights(
        g,
        snap);

      DijkstraShortestPath < Long, RoadEdge > dj =
        new DijkstraShortestPath < > (g);

      var path =
        dj.getPath(
          source,
          target);

      if (path == null) {
        return Double.POSITIVE_INFINITY;
      }

      double totalCost = 0.0;

      for (RoadEdge e:
        path.getEdgeList()) {
        totalCost +=
          routeCost(
            e,
            snap);
      }

      return totalCost;
    }

  }

 static class AlgoStats {
    String name;

    DescriptiveStatistics costStats =
        new DescriptiveStatistics();

    int totalRuns = 0;
    int optimalCount = 0;
    int feasibleCount = 0;

    int tp = 0;
    int fp = 0;
    int fn = 0;
    int tn = 0;

    List<Long> bestRoute =
        new ArrayList<>();

    double bestCost =
        Double.POSITIVE_INFINITY;

    AlgoStats(String name)
    {
        this.name = name;
    }
}

  static class EvaluationSummary {
    Map < String, AlgoStats > map = new LinkedHashMap < > ();
    void addAlgo(String name) {
      map.put(name, new AlgoStats(name));
    }

    void record(String algoName, double cost, boolean optimal, boolean feasible,
      boolean predictedRelevant, boolean actuallyRelevant) {
      AlgoStats s = map.get(algoName);
      if (s == null) return;
      s.totalRuns++; // increment run count every time record is called
      if (feasible) s.feasibleCount++;
      if (optimal) s.optimalCount++;
      if (predictedRelevant && actuallyRelevant) s.tp++;
      else if (predictedRelevant) s.fp++;
      else if (actuallyRelevant) s.fn++;
      if (feasible && Double.isFinite(cost) && !Double.isNaN(cost)) {
        s.costStats.addValue(cost);
      }
    }

    void recordInfeasibleAllAlgorithms() {
      for (String name: map.keySet()) {
        // mark a run for the algo, but do NOT add an infinite cost
        record(name, Double.NaN, false, false, false, false);
      }
    }

    void computeFinalStats(int repeats) {
      // nothing extra here; computed when printing
    }

    private int reasoningRank(
      String algo) {
      if (algo.contains("Forward"))
        return 5;

      if (algo.contains("Backward"))
        return 4;

      if (algo.contains("Fuzzy"))
        return 3;

      if (algo.contains("Knowledge"))
        return 2;

      if (algo.contains("Case"))
        return 1;

      return 0;
    }

    private String getReasoningExplanation(
      String algo) {
      if (algo.contains("Forward")) {
        return "Forward Chaining dynamically applies " +
        "traffic and weather rules, making it " +
        "the strongest real-time reasoning " +
        "approach for route optimisation.";
      }

      if (algo.contains("Backward")) {
        return "Backward Chaining starts from the " +
        "desired goal state and reasons " +
        "backwards to identify the most " +
        "suitable route.";
      }

      if (algo.contains("Fuzzy")) {
        return "Fuzzy Logic handles uncertainty in " +
        "traffic, weather and road quality " +
        "through gradual membership functions " +
        "rather than strict rules.";
      }

      if (algo.contains("Knowledge")) {
        return "Knowledge Graph Reasoning uses " +
        "semantic relationships between " +
        "road categories and conditions to " +
        "guide route selection.";
      }

      if (algo.contains("Case")) {
        return "Case-Based Reasoning retrieves similar " +
        "historical situations and adapts " +
        "previous routing decisions to the " +
        "current scenario.";
      }

      return "No explanation available.";
    }

    private String getSimulationExplanation(
      String algo) {
      if (algo.contains("Case")) {
        return "Achieved a low route cost by " +
        "retrieving historical cases and " +
        "adapting edge weights according " +
        "to previous routing preferences. " +
        "Preferred roads receive reduced " +
        "weights, often producing the " +
        "lowest-cost graph.";
      }

      if (algo.contains("Forward")) {
        return "Applied production rules based on " +
        "traffic and weather conditions. " +
        "Road weights were adjusted using " +
        "rule-based inference before route " +
        "selection.";
      }

      if (algo.contains("Backward")) {
        return "Started with a routing goal and " +
        "worked backwards to identify " +
        "suitable roads. Route costs were " +
        "influenced by goal-driven scoring.";
      }

      if (algo.contains("Fuzzy")) {
        return "Used fuzzy membership functions to " +
        "handle uncertainty in traffic, " +
        "weather and road quality. Edge " +
        "weights were adjusted using fuzzy " +
        "preference values.";
      }

      if (algo.contains("Knowledge")) {
        return "Used inferred road-class preferences " +
        "such as motorway and trunk roads. " +
        "Semantic knowledge was applied to " +
        "modify route selection behaviour.";
      }

      return "No explanation available.";
    }

    void printTable(
    Graph<Long,RoadEdge> graph){

      for (AlgoStats s: map.values()) {
        int nCosts = (int) s.costStats.getN(); // samples with finite cost
        int nRuns = s.totalRuns; // total record() calls (including infeasible)
        double mean = nCosts > 0 ? s.costStats.getMean() : Double.NaN;
        double sd = nCosts > 0 ? s.costStats.getStandardDeviation() : Double.NaN;
        double optPct = nRuns > 0 ? 100.0 * s.optimalCount / nRuns : 0.0;
        double feasPct = nRuns > 0 ? 100.0 * s.feasibleCount / nRuns : 0.0;
        double precision = (s.tp + s.fp) > 0 ? (double) s.tp / (s.tp + s.fp) : 0.0;
        double recall = (s.tp + s.fn) > 0 ? (double) s.tp / (s.tp + s.fn) : 0.0;
        double f1 = (precision + recall) > 0 ? 2 * precision * recall / (precision + recall) : 0.0;
        String time = "O(E log V)";
        String space = "O(V+E)";
        String explain = (s.name.contains("Forward") || s.name.contains("Backward")) ? "High" : "Medium";
        String impl = (s.name.contains("Knowledge")) ? "High" : "Medium";

        System.out.printf("%s | %s | %s | %.1f%% | %.1f%% | %.3f | %.3f | %.3f | %s | %s | %s | %s\n",
          s.name,
          (nCosts > 0 ? String.format("%.3f", mean) : "NaN"),
          (nCosts > 0 ? String.format("%.3f", sd) : "NaN"),
          optPct, feasPct, precision, recall, f1, time, space, explain, impl);
      }

      // Also print confidence intervals for mean cost (95%) using t-distribution
      // 95% Confidence intervals for mean cost (per algorithm):
      System.out.println("\n95% Confidence intervals for mean cost (per algorithm):");
      for (AlgoStats s: map.values()) {
        int nCosts = (int) s.costStats.getN(); // samples with finite cost
        if (nCosts < 2) {
          System.out.println(s.name + ": insufficient samples");
          continue;
        }
        double mean = s.costStats.getMean();
        double sd = s.costStats.getStandardDeviation();
        double se = sd / Math.sqrt(nCosts);
        TDistribution t = new TDistribution(nCosts - 1);
        double tcrit = t.inverseCumulativeProbability(0.975);
        double lo = mean - tcrit * se;
        double hi = mean + tcrit * se;
        System.out.printf("%s : [%.3f, %.3f] (n=%d)\n", s.name, lo, hi, nCosts);
      }

      AlgoStats best = null;

      System.out.println(
        "\n========================================");

      System.out.println(
        "SIMULATION RESULT RANKING");

      System.out.println(
        "========================================");

      List < AlgoStats > actualRanking = new ArrayList < > (map.values());

      actualRanking.sort(
        (a, b) -> {
          double meanA =
          a.costStats.getN() > 0 ?
          a.costStats.getMean() :
            Double.POSITIVE_INFINITY;

          double meanB =
          b.costStats.getN() > 0 ?
          b.costStats.getMean() :
            Double.POSITIVE_INFINITY;

          return Double.compare(
            meanA,
            meanB);
        });

      for (int i = 0; i < actualRanking.size(); i++) {
        AlgoStats s =
          actualRanking.get(i);

        double mean =
          s.costStats.getN() > 0 ?
          s.costStats.getMean() :
          Double.POSITIVE_INFINITY;

        double optimalPct =
          s.totalRuns > 0 ?
          100.0 *
          s.optimalCount /
          s.totalRuns :
          0.0;

        double feasiblePct =
          s.totalRuns > 0 ?
          100.0 *
          s.feasibleCount /
          s.totalRuns :
          0.0;

        System.out.println(
          "\n------------------------------------");

        System.out.println(
          "Rank " +
          (i + 1) +
          " : " +
          s.name);

        System.out.printf(
          "Mean Cost      : %.3f%n",
          mean);

        System.out.printf(
          "Optimal %%      : %.2f%n",
          optimalPct);

        System.out.printf(
          "Feasible %%     : %.2f%n",
          feasiblePct);

        System.out.println(
          "Reason         : " +
          getSimulationExplanation(
            s.name));

    System.out.println(
    "\n====================================");



        System.out.println(
          "------------------------------------");
      }

      System.out.println(
        "\n========================================");



      System.out.println(
        "REASONING-BASED RANKING");

      System.out.println(
        "========================================");

      List < AlgoStats > reasoningRanking =
        new ArrayList < > (map.values());

      reasoningRanking.sort(
        (a, b) ->
        Integer.compare(
          reasoningRank(b.name),
          reasoningRank(a.name)
        ));

      for (int i = 0; i < reasoningRanking.size(); i++) {
        AlgoStats s =
          reasoningRanking.get(i);

        System.out.println(
          "\nRank " +
          (i + 1) +
          " : " +
          s.name);

        System.out.println(
          getReasoningExplanation(
            s.name));
      }



    }


  }
}