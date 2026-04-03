/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useRef, useMemo } from 'react';
import { GoogleGenAI } from "@google/genai";
import { Upload, FileText, Loader2, Search, BarChart3, ScatterChart as ScatterIcon, Activity, Radar as RadarIcon, PieChart as PieIcon } from 'lucide-react';
import { motion } from 'motion/react';
import { 
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer, 
  ScatterChart, Scatter, ZAxis, Cell, AreaChart, Area, Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis
} from 'recharts';
import { Analytics } from '@vercel/analytics/react';

interface EmbeddingResult {
  text: string;
  dimensions: number;
  values: number[];
  category: string;
  x?: number; 
  y?: number; 
}

interface SearchResult extends EmbeddingResult {
  similarity: number;
}

const projectTo2D = (vector: number[], seed: number) => {
  const getRand = (s: number) => {
    const x = Math.sin(s) * 10000;
    return x - Math.floor(x);
  };
  
  let x = 0;
  let y = 0;
  for (let i = 0; i < vector.length; i++) {
    x += vector[i] * (getRand(seed + i) * 2 - 1);
    y += vector[i] * (getRand(seed + i + 1000) * 2 - 1);
  }
  return { x, y };
};

const cosineSimilarity = (vecA: number[], vecB: number[]) => {
  let dotProduct = 0;
  let mA = 0;
  let mB = 0;
  for (let i = 0; i < vecA.length; i++) {
    dotProduct += vecA[i] * vecB[i];
    mA += vecA[i] * vecA[i];
    mB += vecB[i] * vecB[i];
  }
  mA = Math.sqrt(mA);
  mB = Math.sqrt(mB);
  return dotProduct / (mA * mB);
};

export default function App() {
  const [results, setResults] = useState<EmbeddingResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [searchLoading, setSearchLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('甜的水果');
  const [searchResults, setSearchResults] = useState<SearchResult[]>([]);
  const [queryVector, setQueryVector] = useState<number[] | null>(null);
  const [viewMode, setViewMode] = useState<'list' | 'viz'>('list');
  const [selectedItem, setSelectedItem] = useState<EmbeddingResult | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const classifyText = async (ai: any, text: string): Promise<string> => {
    try {
      const response = await ai.models.generateContent({
        model: "gemini-3-flash-preview",
        config: {
          systemInstruction: "你是一个精准的文本分类专家。你的任务是识别输入文本所属的最贴切、最简洁的类别名称（例如：水果、肉类、电子产品、交通工具、文学等）。",
        },
        contents: `请识别以下文本所属的类别名称。只需返回类别名称（2-4个字），不要有任何标点或解释文字。\n文本：${text}`,
      });
      return response.text?.trim() || "其他";
    } catch (err) {
      console.error("Classification error:", err);
      return "未知";
    }
  };

  const generateEmbeddings = async (text: string) => {
    setLoading(true);
    setError(null);
    setSearchResults([]);
    setQueryVector(null);
    try {
      const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
      const lines = text.split('\n').filter(line => line.trim() !== '');
      
      const newResults: EmbeddingResult[] = [];
      
      for (const line of lines) {
        const [embedRes, category] = await Promise.all([
          ai.models.embedContent({
            model: 'gemini-embedding-2-preview',
            contents: [line],
          }),
          classifyText(ai, line)
        ]);
        
        if (embedRes.embeddings && embedRes.embeddings.length > 0) {
          const values = embedRes.embeddings[0].values;
          const projection = projectTo2D(values, 42); 
          newResults.push({
            text: line,
            dimensions: values.length,
            values: values,
            category: category,
            x: projection.x,
            y: projection.y
          });
        }
      }
      
      setResults(newResults);
      if (newResults.length > 0) setSelectedItem(newResults[0]);
    } catch (err) {
      console.error("Embedding error:", err);
      setError("处理文本时出错，请检查 API Key 或网络连接。");
    } finally {
      setLoading(false);
    }
  };

  const handleSearch = async () => {
    if (!searchQuery.trim() || results.length === 0) return;
    
    setSearchLoading(true);
    try {
      const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
      const queryResult = await ai.models.embedContent({
        model: 'gemini-embedding-2-preview',
        contents: [searchQuery],
      });

      if (queryResult.embeddings && queryResult.embeddings.length > 0) {
        const queryVec = queryResult.embeddings[0].values;
        setQueryVector(queryVec);
        const scored = results.map(res => ({
          ...res,
          similarity: cosineSimilarity(queryVec, res.values)
        })).sort((a, b) => b.similarity - a.similarity);
        
        setSearchResults(scored);
        if (scored.length > 0) setSelectedItem(scored[0]);
      }
    } catch (err) {
      console.error("Search error:", err);
      setError("搜索时出错。");
    } finally {
      setSearchLoading(false);
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (event) => {
      const text = event.target?.result as string;
      generateEmbeddings(text);
    };
    reader.readAsText(file);
  };

  const triggerFileInput = () => {
    fileInputRef.current?.click();
  };

  const vectorSignatureData = useMemo(() => {
    if (!selectedItem) return [];
    const step = Math.floor(selectedItem.values.length / 100);
    return selectedItem.values
      .filter((_, i) => i % step === 0)
      .slice(0, 100)
      .map((val, i) => ({ index: i, value: val, dim: i * step }));
  }, [selectedItem]);

  const radarComparisonData = useMemo(() => {
    if (!selectedItem || !queryVector) return [];
    const points = 8;
    const step = Math.floor(selectedItem.values.length / points);
    return Array.from({ length: points }).map((_, i) => {
      const idx = i * step;
      return {
        subject: `维度 ${idx}`,
        A: (selectedItem.values[idx] + 1) / 2, 
        B: (queryVector[idx] + 1) / 2,
        fullMark: 1,
      };
    });
  }, [selectedItem, queryVector]);

  const similarityDistribution = useMemo(() => {
    if (searchResults.length === 0) return [];
    const bins = 10;
    const distribution = Array.from({ length: bins }, (_, i) => ({
      range: `${(i * 10)}-${((i + 1) * 10)}%`,
      count: 0,
    }));

    searchResults.forEach(res => {
      const binIdx = Math.min(Math.floor(res.similarity * 10), 9);
      distribution[binIdx].count++;
    });
    return distribution;
  }, [searchResults]);

  return (
    <div className="min-h-screen bg-slate-50 p-4 md:p-8 font-sans text-slate-900">
      <div className="max-w-7xl mx-auto">
        <header className="mb-12 text-center">
          <motion.h1 
            initial={{ opacity: 0, y: -20 }}
            animate={{ opacity: 1, y: 0 }}
            className="text-4xl font-bold tracking-tight text-slate-900 mb-4"
          >
            语义向量全景探索器
          </motion.h1>
          <motion.p 
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.2 }}
            className="text-slate-500 text-lg"
          >
            深度分析高维向量特征，实时可视化语义夹角与相似度分布
          </motion.p>
        </header>

        <main className="grid grid-cols-1 lg:grid-cols-12 gap-8">
          {/* Left Column: Controls & List */}
          <div className="lg:col-span-3 space-y-6">
            <section>
              <motion.div
                whileHover={{ scale: 1.005 }}
                whileTap={{ scale: 0.995 }}
                onClick={triggerFileInput}
                className="relative group cursor-pointer"
              >
                <div className="absolute -inset-1 bg-gradient-to-r from-blue-600 to-indigo-600 rounded-2xl blur opacity-15 group-hover:opacity-30 transition duration-1000 group-hover:duration-200"></div>
                <div className="relative flex flex-col items-center justify-center p-6 bg-white rounded-2xl border border-slate-200 hover:border-blue-400 transition-colors shadow-sm">
                  <Upload className="w-6 h-6 text-blue-600 mb-2" />
                  <p className="text-sm font-bold text-slate-700">导入文本数据</p>
                  <input type="file" ref={fileInputRef} onChange={handleFileUpload} accept=".txt" className="hidden" />
                </div>
              </motion.div>
            </section>

            {results.length > 0 && (
              <section className="bg-white p-5 rounded-2xl border border-slate-200 shadow-sm space-y-4">
                <div className="flex items-center gap-2">
                  <Search className="w-4 h-4 text-blue-500" />
                  <h2 className="text-xs font-bold text-slate-800 uppercase tracking-wider">语义搜索</h2>
                </div>
                <div className="space-y-3">
                  <input 
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="输入搜索词..."
                    className="w-full px-4 py-2 bg-slate-50 border border-slate-200 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-blue-500/20"
                  />
                  <button
                    onClick={handleSearch}
                    disabled={searchLoading}
                    className="w-full py-2 bg-blue-600 text-white rounded-xl text-sm font-medium hover:bg-blue-700 disabled:opacity-50 transition-colors flex items-center justify-center gap-2"
                  >
                    {searchLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />}
                    搜索
                  </button>
                </div>
              </section>
            )}

            {results.length > 0 && (
              <div className="space-y-3 max-h-[600px] overflow-y-auto pr-2 custom-scrollbar">
                <h3 className="text-[10px] font-bold text-slate-400 uppercase tracking-widest px-2">
                  {searchResults.length > 0 ? "搜索结果 (按相似度)" : "所有条目"}
                </h3>
                {(searchResults.length > 0 ? searchResults : results).map((res, i) => (
                  <div 
                    key={i}
                    onClick={() => setSelectedItem(res)}
                    className={`p-3 rounded-xl border cursor-pointer transition-all ${selectedItem?.text === res.text ? 'bg-blue-50 border-blue-200 ring-1 ring-blue-200' : 'bg-white border-slate-100 hover:border-slate-300'}`}
                  >
                    <div className="flex justify-between items-start mb-1">
                      <p className="text-sm font-medium text-slate-800 line-clamp-1 flex-1">{res.text}</p>
                      {'similarity' in res && (
                        <span className="text-[10px] font-mono font-bold text-blue-600 ml-2">
                          {(res.similarity * 100).toFixed(1)}%
                        </span>
                      )}
                    </div>
                    <span className="text-[10px] text-slate-400 font-bold">{res.category}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="lg:col-span-9 space-y-6">
            {loading ? (
              <div className="h-[700px] flex flex-col items-center justify-center bg-white rounded-3xl border border-slate-200 shadow-sm">
                <Loader2 className="w-12 h-12 text-blue-600 animate-spin mb-4" />
                <p className="text-slate-500 font-medium animate-pulse text-lg">正在构建语义全景图...</p>
              </div>
            ) : results.length === 0 ? (
              <div className="h-[700px] flex flex-col items-center justify-center bg-white rounded-3xl border border-slate-200 border-dashed text-slate-400">
                <ScatterIcon className="w-16 h-16 mb-4 opacity-20" />
                <p className="text-lg">请导入文本数据开启探索</p>
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="md:col-span-2 bg-white p-6 rounded-3xl border border-slate-200 shadow-sm">
                  <div className="flex items-center justify-between mb-6">
                    <div className="flex items-center gap-2">
                      <BarChart3 className="w-5 h-5 text-blue-500" />
                      <h2 className="text-lg font-bold text-slate-800">
                        {searchResults.length > 0 ? `语义匹配排名: ${searchQuery}` : "语义空间投影"}
                      </h2>
                    </div>
                    <div className="flex gap-2">
                      <button onClick={() => setViewMode('list')} className={`px-3 py-1 text-xs rounded-lg ${viewMode === 'list' ? 'bg-blue-600 text-white' : 'bg-slate-100 text-slate-500'}`}>柱状图</button>
                      <button onClick={() => setViewMode('viz')} className={`px-3 py-1 text-xs rounded-lg ${viewMode === 'viz' ? 'bg-blue-600 text-white' : 'bg-slate-100 text-slate-500'}`}>散点图</button>
                    </div>
                  </div>

                  <div className="h-[350px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      {viewMode === 'list' && searchResults.length > 0 ? (
                        <BarChart data={searchResults.slice(0, 15)} layout="vertical" margin={{ left: 60, right: 40 }}>
                          <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#f1f5f9" />
                          <XAxis type="number" domain={[0, 1]} hide />
                          <YAxis dataKey="text" type="category" width={120} tick={{ fontSize: 10, fill: '#64748b' }} axisLine={false} tickLine={false} />
                          <RechartsTooltip 
                            cursor={{ fill: '#f8fafc' }}
                            content={({ active, payload }) => {
                              if (active && payload && payload.length) {
                                return (
                                  <div className="bg-slate-800 text-white p-3 rounded-xl text-xs shadow-2xl">
                                    <p className="font-bold mb-1">{payload[0].payload.text}</p>
                                    <p className="text-blue-300 font-mono">相似度: {(payload[0].value as number * 100).toFixed(2)}%</p>
                                  </div>
                                );
                              }
                              return null;
                            }}
                          />
                          <Bar dataKey="similarity" radius={[0, 4, 4, 0]} animationDuration={1000}>
                            {searchResults.slice(0, 15).map((entry, index) => (
                              <Cell key={`cell-${index}`} fill={entry.similarity > 0.85 ? '#22c55e' : entry.similarity > 0.75 ? '#3b82f6' : '#94a3b8'} />
                            ))}
                          </Bar>
                        </BarChart>
                      ) : (
                        <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                          <XAxis type="number" dataKey="x" hide />
                          <YAxis type="number" dataKey="y" hide />
                          <ZAxis type="number" range={[100, 400]} />
                          <RechartsTooltip 
                            content={({ active, payload }) => {
                              if (active && payload && payload.length) {
                                const data = payload[0].payload;
                                return (
                                  <div className="bg-white p-3 rounded-xl shadow-2xl border border-slate-100 min-w-[150px]">
                                    <p className="text-xs font-bold text-slate-800 mb-1">{data.text}</p>
                                    <p className="text-[10px] text-blue-600 font-bold uppercase">{data.category}</p>
                                    {'similarity' in data && <p className="text-[10px] text-slate-400 mt-1">相似度: {(data.similarity * 100).toFixed(1)}%</p>}
                                  </div>
                                );
                              }
                              return null;
                            }}
                          />
                          <Scatter name="Points" data={searchResults.length > 0 ? searchResults : results} onClick={(d) => setSelectedItem(d)}>
                            {(searchResults.length > 0 ? searchResults : results).map((entry, index) => (
                              <Cell key={`cell-${index}`} fill={selectedItem?.text === entry.text ? '#3b82f6' : '#94a3b8'} className="cursor-pointer" />
                            ))}
                          </Scatter>
                        </ScatterChart>
                      )}
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="bg-white p-6 rounded-3xl border border-slate-200 shadow-sm">
                  <div className="flex items-center gap-2 mb-4">
                    <RadarIcon className="w-4 h-4 text-purple-500" />
                    <h3 className="text-sm font-bold text-slate-800 uppercase tracking-wider">语义夹角对比 (Radar)</h3>
                  </div>
                  <div className="h-[250px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      {queryVector ? (
                        <RadarChart cx="50%" cy="50%" outerRadius="80%" data={radarComparisonData}>
                          <PolarGrid stroke="#e2e8f0" />
                          <PolarAngleAxis dataKey="subject" tick={{ fontSize: 8, fill: '#94a3b8' }} />
                          <PolarRadiusAxis angle={30} domain={[0, 1]} tick={false} axisLine={false} />
                          <Radar name="选中项" dataKey="A" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.5} />
                          <Radar name="搜索词" dataKey="B" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.3} />
                          <RechartsTooltip />
                        </RadarChart>
                      ) : (
                        <div className="flex items-center justify-center h-full text-slate-300 text-xs italic">执行搜索后查看夹角对比</div>
                      )}
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="bg-white p-6 rounded-3xl border border-slate-200 shadow-sm">
                  <div className="flex items-center gap-2 mb-4">
                    <PieIcon className="w-4 h-4 text-emerald-500" />
                    <h3 className="text-sm font-bold text-slate-800 uppercase tracking-wider">相似度分布图</h3>
                  </div>
                  <div className="h-[250px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      {searchResults.length > 0 ? (
                        <BarChart data={similarityDistribution}>
                          <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                          <XAxis dataKey="range" tick={{ fontSize: 8, fill: '#94a3b8' }} axisLine={false} />
                          <YAxis hide />
                          <RechartsTooltip cursor={{ fill: '#f8fafc' }} />
                          <Bar dataKey="count" fill="#10b981" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      ) : (
                        <div className="flex items-center justify-center h-full text-slate-300 text-xs italic">执行搜索后查看分布</div>
                      )}
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="md:col-span-2 bg-white p-6 rounded-3xl border border-slate-200 shadow-sm">
                  <div className="flex items-center justify-between mb-4">
                    <div className="flex items-center gap-2">
                      <Activity className="w-4 h-4 text-indigo-500" />
                      <h3 className="text-sm font-bold text-slate-800 uppercase tracking-wider">向量特征签名 (详细数值)</h3>
                    </div>
                    <div className="text-[10px] font-mono text-slate-400">选中: {selectedItem?.text.slice(0, 20)}...</div>
                  </div>
                  <div className="h-[180px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={vectorSignatureData}>
                        <defs>
                          <linearGradient id="colorVal" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%" stopColor="#6366f1" stopOpacity={0.3}/>
                            <stop offset="95%" stopColor="#6366f1" stopOpacity={0}/>
                          </linearGradient>
                        </defs>
                        <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
                        <XAxis dataKey="dim" hide />
                        <YAxis domain={[-1, 1]} tick={{ fontSize: 8, fill: '#94a3b8' }} />
                        <RechartsTooltip 
                          content={({ active, payload }) => {
                            if (active && payload && payload.length) {
                              return (
                                <div className="bg-slate-900 text-white p-2 rounded shadow-lg text-[10px] font-mono">
                                  维度 {payload[0].payload.dim}: <span className="text-indigo-300">{payload[0].value?.toFixed(6)}</span>
                                </div>
                              );
                            }
                            return null;
                          }}
                        />
                        <Area type="monotone" dataKey="value" stroke="#6366f1" fillOpacity={1} fill="url(#colorVal)" animationDuration={1500} />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="mt-6 p-4 bg-slate-900 rounded-2xl text-white">
                    <div className="grid grid-cols-2 gap-4">
                      <div>
                        <p className="text-[10px] text-slate-500 uppercase font-bold mb-1">自动类别</p>
                        <span className="text-xs text-blue-300">{selectedItem?.category}</span>
                      </div>
                      <div>
                        <p className="text-[10px] text-slate-500 uppercase font-bold mb-1">向量维度</p>
                        <span className="text-xs font-mono">{selectedItem?.dimensions}</span>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </main>

        <footer className="mt-20 py-8 border-t border-slate-200 text-center text-slate-400 text-sm">
           AI是怎么识别数据的-向量语义转义-相似度算法应用分析          
        </footer>
      </div>
      <Analytics />
    </div>
  );
}
