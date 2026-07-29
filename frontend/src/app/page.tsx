"use client";

import { useState, useEffect, useCallback } from "react";
import GarmentSelector from "@/components/GarmentSelector";
import GarmentUploader from "@/components/GarmentUploader";
import MagicMirror from "@/components/MagicMirror";
import StylistChat from "@/components/StylistChat";
import { Garment } from "@/types";
import { Shirt, Sparkles, Grid3x3 } from "lucide-react";

export default function Home() {
  const [garments, setGarments] = useState<Garment[]>([]);
  const [selectedGarmentId, setSelectedGarmentId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [leftPanelTab, setLeftPanelTab] = useState<"closet" | "stylist">("closet");

  const fetchGarments = useCallback(async (query = "") => {
    try {
      const url = query
        ? `http://localhost:8000/api/v1/ingestion/garments?query=${encodeURIComponent(query)}`
        : "http://localhost:8000/api/v1/ingestion/garments";

      const res = await fetch(url);
      const data = await res.json();
      setGarments(data);
    } catch (err) {
      console.error("Failed to fetch garments", err);
    }
  }, []);

  useEffect(() => {
    // Debounce search
    const timer = setTimeout(() => {
      fetchGarments(searchQuery);
    }, 500);
    return () => clearTimeout(timer);
  }, [searchQuery, fetchGarments]);

  return (
    <main className="min-h-screen bg-black text-white p-4 lg:p-8 font-sans">
      <header className="mb-8 flex items-center space-x-3">
        <div className="w-10 h-10 bg-purple-600 rounded-xl flex items-center justify-center shadow-lg shadow-purple-900/20">
          <Shirt className="w-6 h-6 text-white" />
        </div>
        <h1 className="text-2xl font-bold tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-white to-neutral-400">
          VTON Magic Mirror
        </h1>
      </header>

      <div className="grid lg:grid-cols-12 gap-8 max-w-7xl mx-auto h-[85vh]">
        {/* Left Panel: Closet / Stylist (Scrollable) */}
        <div className="lg:col-span-4 flex flex-col space-y-6 h-full overflow-hidden">
          <div className="flex items-center bg-neutral-900 border border-neutral-800 rounded-xl p-1">
            <button
              onClick={() => setLeftPanelTab("closet")}
              className={`flex-1 flex items-center justify-center space-x-1.5 text-sm py-2 rounded-lg transition-colors ${
                leftPanelTab === "closet" ? "bg-neutral-800 text-white" : "text-neutral-500 hover:text-neutral-300"
              }`}
            >
              <Grid3x3 className="w-4 h-4" />
              <span>Browse ({garments.length})</span>
            </button>
            <button
              onClick={() => setLeftPanelTab("stylist")}
              className={`flex-1 flex items-center justify-center space-x-1.5 text-sm py-2 rounded-lg transition-colors ${
                leftPanelTab === "stylist" ? "bg-neutral-800 text-white" : "text-neutral-500 hover:text-neutral-300"
              }`}
            >
              <Sparkles className="w-4 h-4" />
              <span>Ask Stylist</span>
            </button>
          </div>

          {leftPanelTab === "closet" ? (
            <>
              {/* Search Bar */}
              <div className="relative">
                <input
                  type="text"
                  placeholder="Search closet (e.g. 'Red Dress')..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full bg-neutral-900 border border-neutral-700 rounded-xl px-4 py-3 pl-10 text-sm text-white focus:outline-none focus:border-purple-500 transition-colors"
                />
                <svg className="w-4 h-4 text-neutral-500 absolute left-3 top-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z"></path></svg>
              </div>

              <div className="flex-1 overflow-y-auto pr-2 space-y-4 custom-scrollbar">
                <GarmentUploader onUploadComplete={() => fetchGarments(searchQuery)} />
                <GarmentSelector
                  garments={garments}
                  selectedId={selectedGarmentId}
                  onSelect={(id) => setSelectedGarmentId(id)}
                />
              </div>
            </>
          ) : (
            <div className="flex-1 overflow-hidden">
              <StylistChat onSelectGarment={(id) => setSelectedGarmentId(id)} />
            </div>
          )}
        </div>

        {/* Right Panel: Try-On Area (Fixed) */}
        <div className="lg:col-span-8 h-full">
          <MagicMirror selectedGarmentId={selectedGarmentId} />
        </div>
      </div>
    </main>
  );
}
